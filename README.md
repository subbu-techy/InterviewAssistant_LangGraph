# Interview Preparation Agent

A LangGraph-based AI assistant that helps users prepare for job interviews by analyzing their job level and urgency level, then providing personalized preparation suggestions and practice plans.

## Features

- Analyzes user's interview anxiety and job level
- Provides technical, behavioral, and confidence-building suggestions
- Generates quick (under 5 minutes) or deep (10-15 minutes) practice sessions
- Uses GPT-4o-mini for compassionate, actionable advice

## Requirements

- Python 3.8+
- OpenAI API key

## Installation

1. Clone or download the repository.
2. Install dependencies:
   ```
   pip install -r requirements.txt
   ```
3. Create a `.env` file in the root directory and add your OpenAI API key:
   ```
   OPENAI_API_KEY=your_api_key_here
   ```

## Usage

Run the script with your current feeling about the interview:

```bash
python interview_assist_agent.py
```

The script will prompt for input or you can modify the `run_interview_assist` function call with your message.

## Example

```python
run_interview_assist("I'm nervous about my senior developer interview next week")
```

This will generate a personalized practice plan based on your input.
