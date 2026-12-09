# FIFA World Cup 2026 Multilingual AI Assistant
# Streamlit Community Cloud + LangChain + FAISS + Gemini
#
# Required project structure:
# app.py
# requirements.txt
# FIFA_World_Cup_2026/
#   teams.csv
#   players.csv
#   matches.csv
#   full_match_details.csv
#   groups.csv
#   stadiums.csv
#
# Add GEMINI_API_KEY under Streamlit App Settings > Secrets.
# Do not place the API key in this file.

# CPU-based hosting: no Hugging Face ZeroGPU dependency.
import os
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import ast
import json
import re
import unicodedata
from pathlib import Path
from typing import Any

import streamlit as st
import deepl

st.set_page_config(
    page_title="FIFA World Cup 2026 AI Assistant",
    page_icon="⚽",
    layout="wide",
)

import numpy as np
import pandas as pd
from langchain_core.documents import Document
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_google_genai import ChatGoogleGenerativeAI


# ---------------------------------------------------------------------
# 1. Configuration
# ---------------------------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "FIFA_World_Cup_2026"

EMBEDDING_MODEL = os.getenv(
    "EMBEDDING_MODEL",
    "sentence-transformers/all-MiniLM-L6-v2",
)
# Gemini 3.8 Flash is the default; override GEMINI_MODEL in Space variables
# if you want to use another model available to your Gemini API key.
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-3.8-flash")
try:
    GEMINI_API_KEY = str(
        st.secrets.get("GEMINI_API_KEY", os.getenv("GEMINI_API_KEY", ""))
    ).strip()
except Exception:
    GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "").strip()

LANGUAGES = [
    "Automatic (same language as question)",
    "Arabic",
    "English",
    "Urdu",
    "Hindi",
    "French",
    "Spanish",
    "Portuguese",
    "German",
    "Chinese",
    "Japanese",
]

MAX_CONTEXT_CHARS = 28000
RETRIEVAL_K = 15


# ---------------------------------------------------------------------
# 2. Startup validation and dataset loading
# ---------------------------------------------------------------------

REQUIRED_FILES = [
    "teams.csv",
    "players.csv",
    "matches.csv",
    "full_match_details.csv",
    "groups.csv",
    "stadiums.csv",
]

missing_files = [
    filename
    for filename in REQUIRED_FILES
    if not (DATA_DIR / filename).is_file()
]
if missing_files:
    raise FileNotFoundError(
        f"Missing CSV file(s) in '{DATA_DIR}': {', '.join(missing_files)}. "
        "Check that the FIFA_World_Cup_2026 folder is uploaded beside app.py."
    )


def load_csv(filename: str) -> pd.DataFrame:
    """Load one project CSV and normalize its column labels."""
    path = DATA_DIR / filename
    frame = pd.read_csv(path, encoding="utf-8-sig")
    frame.columns = [str(column).strip() for column in frame.columns]
    if frame.empty:
        raise ValueError(f"{filename} loaded successfully but contains no records.")
    return frame


teams_df = load_csv("teams.csv")
players_df = load_csv("players.csv")
matches_df = load_csv("matches.csv")
full_matches_df = load_csv("full_match_details.csv")
groups_df = load_csv("groups.csv")
stadiums_df = load_csv("stadiums.csv")

# Fail early with a useful message rather than crashing later on a KeyError.
REQUIRED_COLUMNS = {
    "teams.csv": {"name", "group"},
    "players.csv": {"Player_Name"},
    "matches.csv": {"team1", "team2"},
    "full_match_details.csv": {"team1", "team2"},
    "groups.csv": {"Group", "Team"},
    "stadiums.csv": {"name"},
}

_loaded_frames = {
    "teams.csv": teams_df,
    "players.csv": players_df,
    "matches.csv": matches_df,
    "full_match_details.csv": full_matches_df,
    "groups.csv": groups_df,
    "stadiums.csv": stadiums_df,
}

for filename, required in REQUIRED_COLUMNS.items():
    actual = set(_loaded_frames[filename].columns)
    absent = sorted(required - actual)
    if absent:
        raise ValueError(
            f"{filename} is missing required column(s): {', '.join(absent)}. "
            f"Columns found: {', '.join(map(str, _loaded_frames[filename].columns))}"
        )

datasets = {
    "Teams": teams_df,
    "Players": players_df,
    "Matches": matches_df,
    "Full Match Details": full_matches_df,
    "Groups": groups_df,
    "Stadiums": stadiums_df,
}


# ---------------------------------------------------------------------
# 3. Data normalization and nested goal extraction
# ---------------------------------------------------------------------

def normalize_text(value: Any) -> str:
    """Normalize text for matching, including accents and extra spaces."""
    if value is None:
        return ""
    if isinstance(value, (list, tuple, set)):
        value = " ".join(str(item) for item in value)
    elif isinstance(value, dict):
        value = json.dumps(value, ensure_ascii=False, default=str)

    try:
        if pd.isna(value):
            return ""
    except (TypeError, ValueError):
        pass

    value = unicodedata.normalize("NFKD", str(value))
    value = "".join(
        character
        for character in value
        if not unicodedata.combining(character)
    )
    return re.sub(r"\s+", " ", value).strip().casefold()


def normalize_question(question: str) -> str:
    """Correct common typing mistakes before processing a question."""

    q = normalize_text(str(question))

    corrections = {
        "plyer": "player",
        "plyers": "players",
        "plaryer": "player",
        "platers": "players",
        "grop": "group",
        "grup": "group",
        "maches": "matches",
        "mach": "match",
        "stadum": "stadium",
        "goel": "goal",
        "goels": "goals",
        "scorred": "scored",
        "countrys": "countries",
        "wrold": "world",
        "cup2026": "cup 2026"
    }

    for wrong, correct in corrections.items():
        q = re.sub(r"\b" + re.escape(wrong) + r"\b", correct, q)

    return q


def safe_value(value: Any) -> str:
    """Convert CSV values to readable text without printing NaN."""
    if value is None:
        return "Not recorded"
    if isinstance(value, (list, tuple, set, np.ndarray)):
        return ", ".join(safe_value(item) for item in value)
    if isinstance(value, dict):
        return json.dumps(value, ensure_ascii=False, default=str)
    try:
        if pd.isna(value):
            return "Not recorded"
    except (TypeError, ValueError):
        pass
    return str(value)


def parse_nested_value(value: Any) -> Any:
    """Parse JSON/Python-literal cells used for score, goals and lineups."""
    if value is None:
        return []
    if isinstance(value, (list, dict)):
        return value
    try:
        if pd.isna(value):
            return []
    except (TypeError, ValueError):
        pass
    if not isinstance(value, str) or not value.strip():
        return []

    for parser in (json.loads, ast.literal_eval):
        try:
            return parser(value)
        except (ValueError, SyntaxError, TypeError, json.JSONDecodeError):
            continue
    return []


def parse_bool(value: Any) -> bool:
    """Safely interpret Boolean-like CSV values such as 'False' and '0'."""
    if isinstance(value, bool):
        return value
    if value is None:
        return False
    if isinstance(value, (int, float)):
        return bool(value)
    normalized = normalize_text(value)
    return normalized in {"true", "1", "yes", "y", "own goal", "penalty"}


goal_records = []

for _, match_row in full_matches_df.iterrows():
    team1 = safe_value(match_row.get("team1", ""))
    team2 = safe_value(match_row.get("team2", ""))
    match_name = f"{team1} vs {team2}"

    for goal_column, scoring_team in (
        ("goals1", team1),
        ("goals2", team2),
    ):
        if goal_column not in full_matches_df.columns:
            continue

        parsed_goals = parse_nested_value(match_row.get(goal_column))
        if isinstance(parsed_goals, dict):
            parsed_goals = [parsed_goals]
        if not isinstance(parsed_goals, list):
            continue

        for goal in parsed_goals:
            if not isinstance(goal, dict):
                continue

            player_name = (
                goal.get("name")
                or goal.get("player")
                or goal.get("scorer")
                or goal.get("player_name")
            )
            if not player_name:
                continue

            goal_records.append(
                {
                    "Player": str(player_name),
                    "Team": scoring_team,
                    "Minute": goal.get(
                        "minute",
                        goal.get("time", goal.get("elapsed", "Not recorded")),
                    ),
                    "Match": match_name,
                    "Date": safe_value(match_row.get("date", "")),
                    "Round": safe_value(match_row.get("round", "")),
                    "Own_Goal": parse_bool(
                        goal.get("owngoal", goal.get("own_goal", False))
                    ),
                    "Penalty": parse_bool(goal.get("penalty", False)),
                }
            )

goals_df = pd.DataFrame(
    goal_records,
    columns=[
        "Player",
        "Team",
        "Minute",
        "Match",
        "Date",
        "Round",
        "Own_Goal",
        "Penalty",
    ],
)
datasets["Goals"] = goals_df


# ---------------------------------------------------------------------
# 4. Build FAISS vector database
# ---------------------------------------------------------------------

documents = []

for dataset_name, frame in datasets.items():
    for row_number, (_, row) in enumerate(frame.iterrows(), start=1):
        content_lines = [
            f"Dataset: {dataset_name}",
            f"Record number: {row_number}",
        ]
        for column, value in row.items():
            if not str(column).startswith("_"):
                content_lines.append(f"{column}: {safe_value(value)}")

        documents.append(
            Document(
                page_content="\n".join(content_lines),
                metadata={
                    "source": dataset_name,
                    "row": row_number,
                },
            )
        )

if not documents:
    raise ValueError("No searchable records were created from the CSV datasets.")

# CPU-based hosting:
# Embeddings and FAISS are initialized lazily and cached by Streamlit.
# Gemini handles answer generation through its API.
_embeddings = None
_vectorstore = None
_retriever = None


@st.cache_resource(show_spinner="Preparing the FIFA dataset search index...")
def get_retriever():
    """Create and cache the CPU embedding model and FAISS index."""
    global _embeddings, _vectorstore, _retriever

    if _retriever is None:
        print("Initializing CPU embeddings and FAISS index...")
        _embeddings = HuggingFaceEmbeddings(
            model_name=EMBEDDING_MODEL,
            model_kwargs={"device": "cpu"},
            encode_kwargs={
                "normalize_embeddings": True,
                "batch_size": 32,
            },
        )
        _vectorstore = FAISS.from_documents(
            documents=documents,
            embedding=_embeddings,
        )
        _retriever = _vectorstore.as_retriever(
            search_type="similarity",
            search_kwargs={"k": RETRIEVAL_K},
        )
        print(f"FAISS index ready: {len(documents)} documents")

    return _retriever


# ---------------------------------------------------------------------
# 5. Gemini model and answer prompts
# ---------------------------------------------------------------------

llm = None
llm_initialization_error = None

if GEMINI_API_KEY:
    try:
        llm = ChatGoogleGenerativeAI(
            model=GEMINI_MODEL,
            google_api_key=GEMINI_API_KEY,
            temperature=0,
            max_retries=2,
            timeout=50,
        )
    except Exception as exc:
        llm_initialization_error = (
            f"{type(exc).__name__}: {str(exc)[:500]}"
        )
        print(f"Gemini initialization failed: {llm_initialization_error}")
else:
    print(
        "GEMINI_API_KEY is not configured. Dataset-based direct answers "
        "will work, but generative answers will be unavailable."
    )


answer_prompt = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            """You are a professional FIFA World Cup 2026 multilingual dataset assistant.

Answer using only the supplied project dataset context and the conversation history.
Do not use outside knowledge to fill missing fields.

LANGUAGE:
- Reply in the language used by the latest user question by default.
- If a response language is explicitly requested, follow that language.
- Support Arabic, English, Urdu, Hindi, French, Spanish, Portuguese, German,
  Chinese, Japanese, and other languages supported by the model.
- Preserve official player/team/club/stadium names, FIFA codes, scores, dates,
  numbers and recorded values.

STRICT DATA GROUNDING:
- Never invent or assume players, teams, matches, scores, dates, venues,
  statistics, group assignments, or goal events.
- If a requested fact is not in the supplied context, say it is not recorded
  in the supplied dataset.
- Clearly distinguish dataset records from independently verified official facts.

COMPLETENESS:
- Answer every part of the question.
- Do not describe a retrieved subset as the complete dataset.
- If the context contains only some matching records, state that limitation.
- Never calculate an overall dataset total from a small retrieved subset.

MATCHES AND GOALS:
- Preserve the recorded match details and goal events.
- Do not invent scorers, minutes, attendance, scores, or venues.
- If records conflict, explain the conflict instead of choosing arbitrarily.

Be clear, useful, concise, and professional.""",
        ),
        (
            "human",
            """RECENT CONVERSATION:
{history}

RETRIEVED DATASET CONTEXT:
{context}

LATEST USER QUESTION:
{question}

Answer the latest question. Use the conversation only to understand references
such as "he", "they", "that match", or "what about his club". Use dataset context
for factual answers.""",
        ),
    ]
)

translation_prompt = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            """You are a precise multilingual translator.
Translate the supplied answer into the requested language.
Preserve all facts, names, numbers, dates, scores, statistics, tables,
bullets, headings and formatting. Do not add, remove, assume, invent,
summarize or shorten information. For Arabic, use natural Modern Standard
Arabic. Return only the translated answer.""",
        ),
        (
            "human",
            """User question: {question}
Requested language: {response_language}

Answer to translate:
{answer}""",
        ),
    ]
)


# ---------------------------------------------------------------------
# 6. Deterministic dataset lookups
# ---------------------------------------------------------------------

def find_team_names_in_text(question: str) -> list[str]:
    """Return team names appearing in a question, in question order."""
    normalized_question = normalize_text(question)
    found = []

    if "name" not in teams_df.columns:
        return found

    candidates = [
        str(name)
        for name in teams_df["name"].dropna().tolist()
        if str(name).strip()
    ]
    candidates.sort(key=len, reverse=True)

    for team in candidates:
        normalized_team = normalize_text(team)
        if not normalized_team:
            continue
        pattern = r"(?<!\w)" + re.escape(normalized_team) + r"(?!\w)"
        if re.search(pattern, normalized_question):
            if team not in found:
                found.append(team)

    found.sort(
        key=lambda team: normalized_question.find(normalize_text(team))
    )
    return found



def find_player_matches(question: str) -> pd.DataFrame:
    """Find player names using exact and approximate name matching."""

    import difflib

    if "Player_Name" not in players_df.columns:
        return players_df.iloc[0:0]

    normalized_question = normalize_question(question)

    player_names = (
        players_df["Player_Name"]
        .dropna()
        .astype(str)
        .unique()
        .tolist()
    )

    # First, try exact name matching.
    exact_matches = []

    for name in sorted(player_names, key=len, reverse=True):
        normalized_name = normalize_text(name)

        if normalized_name and normalized_name in normalized_question:
            exact_matches.append(name)

    if exact_matches:
        best_name = exact_matches[0]
        return players_df[
            players_df["Player_Name"].astype(str).apply(
                lambda x: normalize_text(x) == normalize_text(best_name)
            )
        ]

    # If exact matching fails, compare player names with question words.
    ignored_words = {
        "tell", "about", "player", "players", "who", "is", "the",
        "what", "how", "many", "goals", "goal", "scored", "score",
        "did", "has", "have", "in", "world", "cup", "2026",
        "give", "me", "information", "details", "show"
    }

    words = [
        word for word in normalized_question.split()
        if word not in ignored_words and len(word) >= 4
    ]

    candidates = []

    for size in range(1, min(4, len(words)) + 1):
        for start in range(len(words) - size + 1):
            candidates.append(" ".join(words[start:start + size]))

    best_name = None
    best_score = 0.0

    for name in player_names:
        normalized_name = normalize_text(name)

        name_parts = normalized_name.split()
        name_candidates = [normalized_name] + [
            part for part in name_parts if len(part) >= 4
        ]

        for candidate in candidates:
            for name_candidate in name_candidates:
                score = difflib.SequenceMatcher(
                    None, candidate, name_candidate
                ).ratio()

                if score > best_score:
                    best_score = score
                    best_name = name

    if best_name is not None and best_score >= 0.82:
        return players_df[
            players_df["Player_Name"].astype(str).apply(
                lambda x: normalize_text(x) == normalize_text(best_name)
            )
        ]

    return players_df.iloc[0:0]


def format_frame(frame: pd.DataFrame, max_rows: int | None = None) -> str:
    """Render a dataframe as readable plain text."""
    if frame.empty:
        return "No matching records were found in the supplied dataset."
    if max_rows is not None:
        frame = frame.head(max_rows)
    return frame.to_string(index=False)


def direct_answer(question: str) -> str | None:
    """Answer common factual/count/list/player/match questions directly."""
    q = normalize_question(question)
    
    # FIFA World Cup 2026 host countries
    if (
        "host countries" in q
        or "host nations" in q
        or "hosting countries" in q
        or "who is hosting" in q
        or "which countries host" in q
        or "which country hosts" in q
        or ("host" in q and "world cup" in q)
    ):
        return (
            "The FIFA World Cup 2026 is jointly hosted by "
            "Canada, Mexico, and the United States."
        )
    if not q:
        return "Please enter a question."

    # Dataset totals: these are calculated from the full loaded dataframes.
    count_patterns = [
        (["how many teams", "total teams", "number of teams", "team count"], teams_df, "team"),
        (["how many players", "total players", "number of players", "player count"], players_df, "player"),
        (["how many matches", "total matches", "number of matches", "match count"], matches_df, "match"),
        (["how many groups", "total groups", "number of groups", "group count"], None, "group"),
        (["how many stadiums", "total stadiums", "number of stadiums", "stadium count"], stadiums_df, "stadium"),
        (["how many goals", "total goals", "number of goals", "goal count"], goals_df, "goal"),
    ]

    for phrases, frame, singular in count_patterns:
        if any(phrase in q for phrase in phrases):
            if singular == "group":
                total = (
                    int(groups_df["Group"].nunique())
                    if "Group" in groups_df.columns
                    else int(teams_df["group"].nunique())
                )
            else:
                total = len(frame)
            plural = singular + ("es" if singular == "match" else "s")
            return f"There are {total:,} {plural} in the supplied dataset."

    # Full stadium list.
    if any(
        phrase in q
        for phrase in (
            "all stadiums",
            "list all stadiums",
            "list of stadiums",
            "stadium names",
            "show stadiums",
        )
    ):
        return (
            f"Stadium records in the supplied dataset: {len(stadiums_df)}\n\n"
            + format_frame(stadiums_df)
        )

    # Full team list.
    if any(
        phrase in q
        for phrase in (
            "all countries",
            "country names",
            "all country names",
            "all teams",
            "team names",
            "list of teams",
            "list all teams",
            "participating countries",
            "participating teams",
            "show all teams",
        )
    ):
        return (
            f"Team records in the supplied dataset: {len(teams_df)}\n\n"
            + format_frame(teams_df)
        )

    # Full player list, optionally with a requested range.
    
    # Display all player records or a selected range.
    if any(
        phrase in q
        for phrase in (
            "all players",
            "list all players",
            "list of players",
            "every player",
            "complete player list",
            "complete list of players",
            "player records",
            "show players",
            "show me players",
            "players list",
            "list players",
        )
    ):
        range_match = re.search(
            r"(?:players?|records?)\s*(\d+)\s*(?:to|-)\s*(\d+)",
            q,
        )

        start, end = 1, len(players_df)

        if range_match:
            start = int(range_match.group(1))
            end = int(range_match.group(2))

        total = len(players_df)

        if start < 1 or start > total or end < start:
            return f"Invalid range. Available player records: 1 to {total}."

        end = min(end, total)

        return (
            f"PLAYER_LIST_REQUEST:{start}:{end}"
        )


    # Group lookup: "Which group is Brazil in?"
    if (
        "which group is" in q
        or "what group is" in q
        or "group of" in q
        or ("group" in q and find_team_names_in_text(question))
    ):
        team_candidates = find_team_names_in_text(question)
        if team_candidates:
            selected_team = team_candidates[0]
            team_rows = teams_df[
                teams_df["name"].astype(str).map(normalize_text)
                == normalize_text(selected_team)
            ]
            if not team_rows.empty:
                team = team_rows.iloc[0]
                return f"{team['name']} is in Group {safe_value(team['group'])}."
        return (
            "I could not identify the team name in your question. "
            "Please use the team name as recorded in the dataset."
        )

    # Show teams in a requested group.
    group_match = re.search(r"\bgroup\s+([a-l])\b", q)
    if group_match and any(
        phrase in q
        for phrase in (
            "teams",
            "countries",
            "who is",
            "which teams",
            "list",
            "show",
            "in group",
        )
    ):
        letter = group_match.group(1).upper()
        group_rows = teams_df[
            teams_df["group"].astype(str).str.strip().str.upper() == letter
        ]
        if group_rows.empty:
            return f"No team records were found for Group {letter}."
        return (
            f"Group {letter} — {len(group_rows)} team record(s)\n\n"
            + format_frame(group_rows)
        )

    # Player profile lookup (exact name match from the actual players CSV).
    player_rows = find_player_matches(question)
    if not player_rows.empty:
        return (
            f"Player information from the supplied dataset:\n\n"
            + format_frame(player_rows)
        )

    # Match goal events between two teams.
    mentioned_teams = find_team_names_in_text(question)
    asks_about_goals = any(
        word in q for word in ("goal", "goals", "scored", "scorer")
    )
    if asks_about_goals and len(mentioned_teams) >= 2:
        team1, team2 = mentioned_teams[:2]
        match_keys = {
            normalize_text(f"{team1} vs {team2}"),
            normalize_text(f"{team2} vs {team1}"),
        }
        goal_rows = goals_df[
            goals_df["Match"].astype(str).map(normalize_text).isin(match_keys)
        ].copy()

        for team in (team1, team2):
            if re.search(
                r"\bfor\s+" + re.escape(normalize_text(team)) + r"\b",
                q,
            ):
                goal_rows = goal_rows[
                    goal_rows["Team"].astype(str).map(normalize_text)
                    == normalize_text(team)
                ]
                break

        if goal_rows.empty:
            return (
                "No goal events for this match were found in the supplied "
                "goal records."
            )
        return (
            "Goal events recorded in the supplied dataset:\n\n"
            + format_frame(
                goal_rows[
                    ["Player", "Team", "Minute", "Own_Goal", "Penalty"]
                ]
            )
        )

    # Detailed match lookup between two named teams.
    asks_about_match = any(
        word in q
        for word in (
            "match",
            "fixture",
            "attendance",
            "venue",
            "stadium",
            "half time",
            "half-time",
            "full time",
            "full-time",
            "score",
        )
    )
    if asks_about_match and len(mentioned_teams) >= 2:
        team1, team2 = mentioned_teams[:2]
        col_a = full_matches_df["team1"].astype(str).map(normalize_text)
        col_b = full_matches_df["team2"].astype(str).map(normalize_text)

        match_rows = full_matches_df[
            (
                (col_a == normalize_text(team1))
                & (col_b == normalize_text(team2))
            )
            | (
                (col_a == normalize_text(team2))
                & (col_b == normalize_text(team1))
            )
        ]

        if match_rows.empty:
            return "No matching match record was found in the supplied dataset."

        match = match_rows.iloc[0]
        output_lines = []
        preferred_columns = [
            "team1",
            "team2",
            "date",
            "time",
            "round",
            "group",
            "score",
            "ground",
            "attendance",
            "lineup",
            "bookings",
            "referees",
            "penalties",
            "goals1",
            "goals2",
        ]

        for column in preferred_columns:
            if column not in full_matches_df.columns:
                continue
            value = match.get(column)
            parsed = parse_nested_value(value)
            if isinstance(parsed, (dict, list)) and parsed:
                rendered = json.dumps(parsed, ensure_ascii=False, default=str)
            else:
                rendered = safe_value(value)
            output_lines.append(f"{column}: {rendered}")

        return (
            "Match details recorded in the supplied dataset:\n\n"
            + "\n".join(output_lines)
        )

    # Player goal total / scoring record by player name.
    if any(word in q for word in ("goals", "scored", "scoring")):
        goal_player_matches = [
            str(name)
            for name in goals_df["Player"].dropna().unique().tolist()
            if normalize_text(name) and normalize_text(name) in q
        ]
        if goal_player_matches:
            chosen_player = goal_player_matches[0]
            player_goal_rows = goals_df[
                goals_df["Player"].astype(str).map(normalize_text)
                == normalize_text(chosen_player)
            ]
            return (
                f"Goal records for {chosen_player} in the supplied dataset:\n\n"
                + format_frame(player_goal_rows)
            )

    return None


# ---------------------------------------------------------------------
# 7. Conversation-aware retrieval and RAG response
# ---------------------------------------------------------------------

def history_to_text(history: Any, max_turns: int = 6) -> str:
    """Convert Gradio message history into a compact text transcript."""
    if not history:
        return "No earlier conversation."

    lines = []
    for item in list(history)[-max_turns * 2 :]:
        if isinstance(item, dict):
            role = str(item.get("role", "user")).strip().upper()
            content = item.get("content", "")
            if isinstance(content, list):
                content = " ".join(
                    str(part.get("text", part))
                    if isinstance(part, dict)
                    else str(part)
                    for part in content
                )
            lines.append(f"{role}: {str(content)}")
        elif isinstance(item, (list, tuple)) and len(item) >= 2:
            lines.append(f"USER: {item[0]}")
            lines.append(f"ASSISTANT: {item[1]}")

    return "\n".join(lines) if lines else "No earlier conversation."


def build_retrieval_query(question: str, history_text: str) -> str:
    """Add recent conversation so short follow-up questions retrieve the right data."""
    if history_text == "No earlier conversation.":
        return question
    return f"Recent conversation:\n{history_text}\n\nCurrent question:\n{question}"


def retrieve_context(question: str, history_text: str) -> str:
    """Retrieve matching FAISS documents and return their text."""
    retrieval_query = build_retrieval_query(question, history_text)
    retrieved_docs = get_retriever().invoke(retrieval_query)

    if not retrieved_docs:
        return ""

    # Remove duplicate document text while preserving retrieval order.
    unique_text = []
    seen = set()
    for doc in retrieved_docs:
        content = str(doc.page_content).strip()
        if content and content not in seen:
            seen.add(content)
            unique_text.append(content)

    return "\n\n".join(unique_text)


def generate_rag_answer(
    question: str,
    history_text: str,
    context: str,
) -> str:
    """Generate an answer with Gemini, or provide retrieved evidence if unavailable."""
    if not context.strip():
        return (
            "I could not find relevant records for that question in the "
            "supplied FIFA World Cup 2026 datasets."
        )

    if llm is None:
        return (
            "Gemini is not available, so I cannot generate a full natural-language "
            "answer right now. Here are the relevant records retrieved from the "
            "project datasets:\n\n"
            + context[:12000]
        )

    try:
        chain = answer_prompt | llm | StrOutputParser()
        answer = chain.invoke(
            {
                "history": history_text,
                "context": context[:MAX_CONTEXT_CHARS],
                "question": question,
            }
        )
        answer = str(answer).strip()
        if not answer:
            return "Gemini returned an empty response. Please try the question again."
        return answer
    except Exception as exc:
        error_text = f"{type(exc).__name__}: {str(exc)}"
        print(f"Gemini answer generation failed: {error_text}")

        lowered = error_text.casefold()
        if any(term in lowered for term in ("429", "quota", "resource_exhausted")):
            reason = (
                "Gemini's API quota or request limit has been reached. "
                "Please try again after the quota resets."
            )
        elif any(term in lowered for term in ("timeout", "deadline")):
            reason = "Gemini took too long to respond. Please try again."
        elif any(term in lowered for term in ("api key", "permission", "unauthorized", "403", "401")):
            reason = (
                "Gemini could not authenticate. Check the GEMINI_API_KEY "
                "secret in your Hugging Face Space settings."
            )
        elif any(term in lowered for term in ("not found", "404", "model")):
            reason = (
                f"Gemini model '{GEMINI_MODEL}' could not be used. "
                "Check the GEMINI_MODEL Space variable and model access."
            )
        else:
            reason = (
                "Gemini could not complete the response. The relevant dataset "
                "records are shown below so the chatbot does not return an empty answer."
            )

        return reason + "\n\nRetrieved dataset records:\n\n" + context[:10000]



def ask_football(
    question: str,
    history: Any = None,
) -> str:
    """Answer FIFA World Cup questions using direct dataset lookup or RAG."""

    import difflib
    import re
    import unicodedata

    question = str(question or "").strip()

    if not question:
        return "Please enter a question."

    def normalize(value):
        value = str(value or "").strip().casefold()
        value = unicodedata.normalize("NFKD", value)
        value = "".join(
            char for char in value
            if not unicodedata.combining(char)
        )
        value = re.sub(r"[^a-z0-9 ]", " ", value)
        return " ".join(value.split())

    def find_player():
        if "players_df" not in globals() or players_df.empty:
            return None

        names = (
            players_df["Player_Name"]
            .dropna()
            .astype(str)
            .unique()
            .tolist()
        )

        # Remove common question wording to isolate the player name.
        search_text = normalize(question)

        for phrase in [
            "tell me about",
            "tell about",
            "who is",
            "information about",
            "player information",
            "what about",
            "describe",
        ]:
            search_text = search_text.replace(phrase, " ")

        search_text = " ".join(search_text.split())

        # First try exact name or surname matching.
        exact_matches = [
            name for name in names
            if normalize(name) in search_text
            or search_text in normalize(name)
        ]

        if exact_matches:
            selected_name = max(
                exact_matches,
                key=lambda name: len(normalize(name))
            )
        else:
            # Handle minor spelling differences, such as
            # "osman dembele" versus "Ousmane Dembélé".
            normalized_names = {
                normalize(name): name for name in names
            }
            close_matches = difflib.get_close_matches(
                search_text,
                list(normalized_names.keys()),
                n=1,
                cutoff=0.72,
            )

            if not close_matches:
                return None

            selected_name = normalized_names[close_matches[0]]

        records = players_df[
            players_df["Player_Name"].astype(str).apply(normalize)
            == normalize(selected_name)
        ]

        if records.empty:
            return None

        return records.iloc[0]

    def format_player(record):
        fields = [
            ("Player", "Player_Name"),
            ("Country", "Team"),
            ("FIFA Code", "FIFA_Code"),
            ("Group", "Group"),
            ("Jersey Number", "Jersey_Number"),
            ("Position", "Position"),
            ("Club", "Club"),
            ("Club Country", "Club_Country"),
            ("Date of Birth", "Date_of_Birth"),
        ]

        lines = ["Player information from the supplied dataset:"]

        for label, column in fields:
            if column in players_df.columns:
                value = record.get(column, "")
                if pd.notna(value) and str(value).strip():
                    lines.append(f"- **{label}:** {value}")

        return "\n".join(lines)

    try:
        player_record = find_player()

        
        # Handle individual player goal questions.
        if (
            player_record is not None
            and re.search(r"\bgoals?\b", normalize(question))
        ):
            player_name = str(player_record["Player_Name"])

            all_matching_goals = goals_df[
                goals_df["Player"].astype(str).apply(normalize)
                == normalize(player_name)
            ].copy()

            personal_goals = all_matching_goals.copy()

            # Exclude own goals from the player's personal goal total.
            if "Own_Goal" in personal_goals.columns:
                own_goal_values = (
                    personal_goals["Own_Goal"]
                    .astype(str)
                    .str.strip()
                    .str.casefold()
                )

                personal_goals = personal_goals[
                    ~own_goal_values.isin(["true", "1", "yes"])
                ]

            total_goals = len(personal_goals)

            if all_matching_goals.empty:
                return (
                    f"**{player_name}** has no goal records "
                    "in the supplied FIFA World Cup 2026 dataset."
                )

            display_columns = [
                column for column in [
                    "Team", "Minute", "Match",
                    "Date", "Round", "Own_Goal", "Penalty"
                ]
                if column in all_matching_goals.columns
            ]

            details = all_matching_goals[display_columns]

            return (
                f"**{player_name}** scored **{total_goals} personal goals** "
                "in the supplied FIFA World Cup 2026 dataset.\n\n"
                "**Recorded goal events:**\n\n"
                + details.to_string(index=False)
            )

        # Handle individual player information directly.
        if player_record is not None:
            return format_player(player_record)

    except Exception as exc:
        print(
            f"Direct player lookup failed: "
            f"{type(exc).__name__}: {exc}"
        )

    # Keep your existing direct-answer logic for other questions.
    try:
        direct = direct_answer(question)

        if direct is not None:
            return direct

    except Exception as exc:
        print(
            f"Direct dataset lookup failed: "
            f"{type(exc).__name__}: {exc}"
        )

    history_text = history_to_text(history)

    try:
        context = retrieve_context(question, history_text)

    except Exception as exc:
        print(
            f"FAISS retrieval failed: "
            f"{type(exc).__name__}: {exc}"
        )

        return (
            "I could not retrieve the requested information "
            "from the dataset. Please try again."
        )

    try:
        return generate_rag_answer(
            question,
            history_text,
            context,
        )

    except Exception as exc:
        print(
            f"RAG answer generation failed: "
            f"{type(exc).__name__}: {exc}"
        )

        return (
            "I could not generate an answer for this question. "
            "Please try again."
        )


def apply_requested_language(answer, question, response_language):
    """Translate chatbot answers using DeepL instead of Gemini."""

    if not answer:
        return answer

    if (
        not response_language
        or response_language == "Automatic (same language as question)"
    ):
        return answer

    language_codes = {
        "arabic": "AR",
        "chinese": "ZH",
        "english": "EN-US",
        "french": "FR",
        "german": "DE",
        "hindi": "HI",
        "italian": "IT",
        "japanese": "JA",
        "korean": "KO",
        "portuguese": "PT-PT",
        "russian": "RU",
        "spanish": "ES",
        "turkish": "TR",
    }

    target_lang = language_codes.get(response_language.strip().casefold())

    if not target_lang:
        st.warning(
            f"{response_language} is not configured in the DeepL language mapping."
        )
        return answer

    if "DEEPL_AUTH_KEY" not in st.secrets:
        st.error("DeepL API key is missing from Streamlit Secrets.")
        return answer

    try:
        translator = deepl.DeepLClient(st.secrets["DEEPL_AUTH_KEY"])

        result = translator.translate_text(
            answer,
            target_lang=target_lang
        )

        translated_answer = str(result.text).strip()

        if not translated_answer:
            st.warning("DeepL returned an empty translation.")
            return answer

        return translated_answer

    except Exception as exc:
        st.error(
            f"Translation failed: {type(exc).__name__}: {exc}"
        )
        return answer
# ---------------------------------------------------------------------
# 8. Streamlit chatbot interface
# ---------------------------------------------------------------------

st.title("⚽ FIFA World Cup 2026 Multilingual AI Assistant")
st.caption(
    "Ask questions about teams, groups, players, matches, goals and stadiums. "
    "Answers are grounded in the supplied project datasets, not a live FIFA feed."
)

with st.sidebar:
    st.subheader("Chat settings")
    response_language = st.selectbox(
        "Select response language",
        options=LANGUAGES,
        index=0,
    )
    if st.button("Clear conversation", use_container_width=True):
        st.session_state.messages = []
        st.rerun()

    st.divider()
    st.caption(
        "Data coverage: teams, players, matches, full match details, "
        "groups, stadiums and extracted goal events."
    )

if "messages" not in st.session_state:
    st.session_state.messages = []

# Display previous conversation turns.
for chat_message in st.session_state.messages:
    with st.chat_message(chat_message["role"]):
        st.markdown(chat_message["content"])

# Suggested questions are available before the first question.
if not st.session_state.messages:
    st.markdown("**Try asking:**")
    examples = [
        "How many teams are participating?",
        "Which group is Brazil in?",
        "Tell me about Cristiano Ronaldo.",
        "Tell me about Neymar.",
        "Show the match details between Brazil and Morocco.",
        "Who scored the goals in Brazil vs Morocco?",
        "List all stadiums.",
    ]
    example_columns = st.columns(2)
    selected_example = None
    for index, example in enumerate(examples):
        with example_columns[index % 2]:
            if st.button(example, key=f"example_{index}", use_container_width=True):
                selected_example = example

    if selected_example:
        prompt = selected_example
    else:
        prompt = st.chat_input("Ask about FIFA World Cup 2026...")
else:
    prompt = st.chat_input("Ask a follow-up question...")

if prompt:
    prompt = str(prompt).strip()
    if prompt:
        # Save and display the user's message.
        st.session_state.messages.append(
            {"role": "user", "content": prompt}
        )
        with st.chat_message("user"):
            st.markdown(prompt)

        # Pass earlier turns to the existing conversation-aware function.
        conversation_history = st.session_state.messages[:-1]

        with st.chat_message("assistant"):
            with st.spinner("Searching the FIFA dataset and preparing an answer..."):
                try:
                    answer = ask_football(prompt, conversation_history)
                    answer = apply_requested_language(
                        answer=str(answer),
                        question=prompt,
                        response_language=str(response_language or LANGUAGES[0]),
                    )
                    answer = str(answer)
                except Exception as exc:
                    print(
                        f"Streamlit chat failed: {type(exc).__name__}: {exc}"
                    )
                    answer = (
                        "Sorry, I could not complete that request because "
                        "an internal error occurred. Please try again. "
                        "The exact error has been recorded in the app logs."
                    )

            st.markdown(answer)

        st.session_state.messages.append(
            {"role": "assistant", "content": answer}
        )
