# GenAI Project Scripts

This directory contains utility scripts for project management, deployment, and maintenance.

## Available Scripts

### `run_demo.py`
Quick demonstration script that showcases all major features of the GenAI Project.

```bash
python scripts/run_demo.py
```

### `setup_project.py`
Project setup and initialization script for new installations.

```bash
python scripts/setup_project.py
```

### `start_api.py`
Convenience script to start the FastAPI server with production settings.

```bash
python scripts/start_api.py --host 0.0.0.0 --port 8000
```

### `start_streamlit.py`
Launch the Streamlit web interface.

```bash
python scripts/start_streamlit.py
```

### `check_config.py`
Validate configuration and API keys.

```bash
python scripts/check_config.py
```

### `cleanup.py`
Clean up temporary files and old generated content.

```bash
python scripts/cleanup.py --days 7  # Remove files older than 7 days
```