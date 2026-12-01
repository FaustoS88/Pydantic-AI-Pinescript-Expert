# PineScript Expert Agent: Scripts Overview

This document provides a comprehensive overview of all the scripts in the PineScript Expert Agent project, explaining their purpose, functionality, and usage order.

## Core Components

### 1. `agent.py`
**Purpose**: Main implementation of the PineScript Expert Agent using Pydantic AI.
**Features**:
- Defines the agent with OpenAI/OpenRouter model configuration
- Implements the retrieval tool for searching Pine Script documentation
- Contains the dependency injection mechanism for database and API connections
- Handles API key management and validation

### 2. `db.py`
**Purpose**: Holds the database schema and connection, plus the commands to set up, inspect and clear the database.
**Features**:
- `init` creates the pgvector extension, the `pinescript_docs` table and its indexes, then lists the tables and extensions
- `count`, `list` and `view` show the stored chunks, and `search` prints the 5 closest to a query
- `clear` deletes every chunk after you type DELETE, keeping the schema
- Validates the schema for `run.py check` and the Streamlit UI
**Usage**: `python db.py init` after installing the dependencies; `python db.py -h` lists the commands.

## Data Management Scripts

### 3. `pinescript_crawler.py`
**Purpose**: Crawls the TradingView Pine Script documentation.
**Features**:
- Fetches the TradingView pages over plain HTTP, or with `--browser` through Crawl4AI's headless browser
- Converts them to markdown and splits them into chunks
- Generates embeddings and stores in the database
**Usage**: Run after `python db.py init` to populate the database with documentation.

## User Interface Scripts

### 4. `run.py`
**Purpose**: Main entry point that provides multiple command options.
**Features**:
- `interactive`: Launches interactive shell
- `query`: Processes a single query
- `check`: Verifies database setup
**Usage**: The recommended way to interact with the agent.

### 5. `interactive.py`
**Purpose**: Provides an interactive command-line interface.
**Features**:
- Command-line conversation with the agent
- History management
- Example queries
**Usage**: Run directly or through `run.py interactive`.

### 6. `streamlit_ui.py`
**Purpose**: Streamlit UI with persistent conversation history.
**Features**:
- Saves chat history to disk
- Maintains conversation context between sessions
- Same features as the regular Streamlit UI
- Example queries
- Status monitoring for database and API keys

**Usage**: Run with `streamlit run streamlit_ui.py`

## Debugging and Testing Scripts

### 7. `api_debug.py`
**Purpose**: Debugging tool for API connections.
**Features**:
- Tests OpenAI API connection
- Diagnoses API key issues
- Tests various client configurations
**Usage**: Use when troubleshooting API connection problems.

## Setup Process Workflow

For a new installation, follow these steps in order:

1. **Initial Setup**: 
   ```bash
   python -m venv venv && source venv/bin/activate
   pip install .
   cp -n .env.example .env
   ```
   This installs the dependencies and creates the configuration file for your API keys.

2. **Database Initialization**:
   ```bash
   python db.py init
   ```
   This creates the necessary database schema with pgvector support.

3. **Populate the Database** (Crawl documentation):
   ```bash
   python pinescript_crawler.py
   ```

4. **Verify Setup**:
   ```bash
   python run.py check
   ```
   This confirms that everything is set up correctly.

5. **Run the Agent** (choose one interface):
   ```bash
   # Command-line interface
   python run.py interactive
   
   # Web interface
   streamlit run streamlit_ui.py 
   ```

## Maintenance Tasks

- **Clear Database**: If you need to start fresh with documentation:
  ```bash
  python db.py clear
  ```

- **Inspect Database**: To check the contents of the database:
  ```bash
  python db.py count
  python db.py list
  python db.py search "your query"
  ```

- **Debug API Issues**: If you encounter API problems:
  ```bash
  python api_debug.py
  ```