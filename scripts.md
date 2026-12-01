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

### 2. `db_schema.py`
**Purpose**: Defines the database schema for storing Pine Script documentation.
**Features**:
- Creates tables with pgvector support for vector embeddings
- Includes validation functions to verify the database setup
- Defines the schema for the `pinescript_docs` table

## Setup and Initialization Scripts

### 3. `init_db.py`
**Purpose**: Initializes the database with the required schema.
**Features**:
- Creates necessary tables and extensions
- Verifies that pgvector is installed
- Checks and reports on database connection status
**Usage**: Run after installing the dependencies to prepare the database.

## Data Management Scripts

### 4. `clear_database.py`
**Purpose**: Utility to clear the database for a fresh start.
**Features**:
- Removes all data from the pinescript_docs table
- Keeps schema intact
- Provides confirmation prompt for safety

### 5. `pinescript_crawler.py`
**Purpose**: Crawls the TradingView Pine Script documentation.
**Features**:
- Fetches the TradingView pages over plain HTTP, or with `--browser` through Crawl4AI's headless browser
- Converts them to markdown and splits them into chunks
- Generates embeddings and stores in the database
**Usage**: Run after `init_db.py` to populate the database with documentation.

### 6. `db_inspect.py`
**Purpose**: Utility to inspect and query the database.
**Features**:
- Counts entries in the database
- Lists document titles and URLs
- Tests search functionality
- Verifies vector quality

## User Interface Scripts

### 7. `run.py`
**Purpose**: Main entry point that provides multiple command options.
**Features**:
- `interactive`: Launches interactive shell
- `query`: Processes a single query
- `check`: Verifies database setup
**Usage**: The recommended way to interact with the agent.

### 8. `interactive.py`
**Purpose**: Provides an interactive command-line interface.
**Features**:
- Command-line conversation with the agent
- History management
- Example queries
**Usage**: Run directly or through `run.py interactive`.

### 9. `streamlit_ui.py`
**Purpose**: Streamlit UI with persistent conversation history.
**Features**:
- Saves chat history to disk
- Maintains conversation context between sessions
- Same features as the regular Streamlit UI
- Example queries
- Status monitoring for database and API keys

**Usage**: Run with `streamlit run streamlit_ui.py`

## Debugging and Testing Scripts

### 10. `api_debug.py`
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
   python init_db.py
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
  python clear_database.py
  ```

- **Inspect Database**: To check the contents of the database:
  ```bash
  python db_inspect.py count
  python db_inspect.py list
  python db_inspect.py search "your query"
  ```

- **Debug API Issues**: If you encounter API problems:
  ```bash
  python api_debug.py
  ```