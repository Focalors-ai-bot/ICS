import uvicorn
import os
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()

def start_server():
    os.chdir(Path(__file__).parent)

    uvicorn.run(
        app="main:app",
        host='0.0.0.0',
        port=8000,
        access_log=False,
        log_level="info",
        reload=True
    )


if __name__ == "__main__":
    start_server()
