from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import List
import numpy as np
from model_definition import ANN
from fastapi.staticfiles import StaticFiles
import uvicorn

app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

model_version = "model_v3.npz"
model = ANN([1,1,1])
model.load_npz(model_version)

class ImageRequest(BaseModel):
    pixels: List[float]

@app.post("/infer")
def infer(request: ImageRequest):
    raw_prediction = model.predict(request.pixels)
    
    # 2. Force conversion to a standard Python List
    # np.array(...) ensures it wraps nicely, and .tolist() converts strictly to Python types
    clean_list = np.array(raw_prediction).tolist()
    
    # We want a single list [0.1, 0.9...], not a list of lists.
    if isinstance(clean_list, list) and len(clean_list) > 0:
        if isinstance(clean_list[0], list):
            final_prediction = clean_list[0]
        else:
            final_prediction = clean_list
    else:
        final_prediction = []

    return {"predictions": final_prediction}

app.mount("/", StaticFiles(directory="public", html=True), name="public")


if __name__ == "__main__":
    uvicorn.run(
        app,
        host="0.0.0.0",
        port=8888
    )
