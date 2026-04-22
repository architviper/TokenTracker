"""Entry point: `python run.py` starts the dashboard on http://localhost:8777"""

import uvicorn

if __name__ == "__main__":
    uvicorn.run("src.api:app", host="0.0.0.0", port=8777, reload=True)
