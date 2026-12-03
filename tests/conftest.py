"""Shared test setup: dotenv is off in the test process, and the OpenAI key is a dummy."""

import os

import dotenv

dotenv.load_dotenv = lambda *args, **kwargs: False
os.environ["OPENAI_API_KEY"] = "sk-dummy"
