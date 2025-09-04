# Contributing to GenAI Project

We love your input! We want to make contributing to GenAI Project as easy and transparent as possible, whether it's:

- Reporting a bug
- Discussing the current state of the code
- Submitting a fix
- Proposing new features
- Becoming a maintainer

## Development Process

We use GitHub to host code, to track issues and feature requests, as well as accept pull requests.

### Pull Requests

Pull requests are the best way to propose changes to the codebase. We actively welcome your pull requests:

1. Fork the repo and create your branch from `main`.
2. If you've added code that should be tested, add tests.
3. If you've changed APIs, update the documentation.
4. Ensure the test suite passes.
5. Make sure your code lints.
6. Issue that pull request!

### Development Setup

1. **Clone your fork:**
```bash
git clone https://github.com/yourusername/genai-project.git
cd genai-project
```

2. **Create virtual environment:**
```bash
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
```

3. **Install in development mode:**
```bash
pip install -e .
pip install -r requirements.txt
pip install -r requirements-dev.txt  # Development dependencies
```

4. **Set up pre-commit hooks:**
```bash
pre-commit install
```

### Code Style

- We use [Black](https://black.readthedocs.io/) for code formatting
- We use [flake8](https://flake8.pycqa.org/) for linting
- We use [mypy](http://mypy-lang.org/) for type checking

Run before committing:
```bash
black src/ tests/ examples/
flake8 src/ tests/ examples/
mypy src/
```

### Testing

- Write unit tests for new functionality
- Ensure all tests pass: `python tests/run_tests.py`
- Include integration tests when adding new providers
- Mock external API calls in unit tests

### Documentation

- Update docstrings for new functions/classes
- Add examples to README for new features
- Update API documentation if changing interfaces
- Add Jupyter notebook examples for major features

## Any Contributions You Make Will Be Under the MIT Software License

When you submit code changes, your submissions are understood to be under the same [MIT License](http://choosealicense.com/licenses/mit/) that covers the project.

## Report Bugs Using GitHub Issues

We use GitHub issues to track public bugs. Report a bug by [opening a new issue](https://github.com/yourusername/genai-project/issues).

**Great Bug Reports** tend to have:

- A quick summary and/or background
- Steps to reproduce
- What you expected would happen
- What actually happens
- Notes (possibly including why you think this might be happening, or stuff you tried that didn't work)

## Feature Requests

We welcome feature requests! Please:

1. Check if the feature already exists
2. Check if someone else has requested it
3. Provide a clear description of the problem and solution
4. Include examples of how the feature would be used

## Code of Conduct

### Our Pledge

We pledge to make participation in our project a harassment-free experience for everyone.

### Our Standards

Examples of behavior that contributes to creating a positive environment include:

- Using welcoming and inclusive language
- Being respectful of differing viewpoints and experiences
- Gracefully accepting constructive criticism
- Focusing on what is best for the community

### Enforcement

Instances of abusive, harassing, or otherwise unacceptable behavior may be reported by contacting the project team.

## License

By contributing, you agree that your contributions will be licensed under its MIT License.