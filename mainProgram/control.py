import os
import threading
import uuid
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import predict_import

app = FastAPI()

# 設定 CORS (確保網頁可以跨域呼叫)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# 用於儲存任務狀態的字典 (記憶體資料庫)
prediction_tasks = {}

class PredictRequest(BaseModel):
    task_name: str
    sequence: str
    email: str = None

def clean_fasta_sequence(raw_sequence: str) -> str:
    lines = raw_sequence.splitlines()
    cleaned_lines = [line.strip() for line in lines if line.strip()]
    return "\n".join(cleaned_lines)


# === 🟢 已經修正：背景執行模型的函式 ===
def run_model_background(task_id: str):
    try:
        # 呼叫你真實的預測程式
        results = predict_import.run_prediction()
        
        if results is None:
            prediction_tasks[task_id] = {"status": "error", "message": "Prediction returned None"}
        else:
            # 你的 results 已經是完美的格式了，直接存進去，不用任何轉換！
            prediction_tasks[task_id] = {"status": "completed", "data": results}
            
    except Exception as e:
        print(f"背景運算發生錯誤: {e}")
        prediction_tasks[task_id] = {"status": "error", "message": str(e)}

# === API 1：接收上傳與啟動任務 ===
@app.post("/predict")
async def predict(req: PredictRequest):
    data_dir = "../data"
    if not os.path.exists(data_dir):
        os.makedirs(data_dir)
    
    file_path = os.path.join(data_dir, "test.fasta")
    cleaned_seq = clean_fasta_sequence(req.sequence)

    try:
        with open(file_path, "w", encoding="utf-8") as f:
            f.write(cleaned_seq) 
        print(f"成功寫入檔案: {file_path}")
    except Exception as e:
        print(f"寫入失敗: {e}")
        return {"status": "error", "message": "File write failed"}

    # 1. 產生一個專屬的任務 ID
    task_id = str(uuid.uuid4())[:8]
    
    # 2. 將任務標記為「處理中」
    prediction_tasks[task_id] = {"status": "processing"}

    # 3. 開啟背景 Thread 執行預測，這樣 API 就不會卡住
    thread = threading.Thread(target=run_model_background, args=(task_id,))
    thread.start()

    # 4. 立刻回傳成功訊息給前端
    return {
        "status": "started", 
        "task_id": task_id,
        "message": "上傳成功！模型正在背景分析中..."
    }

# === API 2：前端用來查詢進度的接口 ===
@app.get("/check_status/{task_id}")
async def check_status(task_id: str):
    task = prediction_tasks.get(task_id)
    if not task:
        return {"status": "not_found", "message": "Task ID 不存在"}
    
    # 直接回傳該任務目前的狀態 (processing, completed, or error)
    return task

if __name__ == "__main__":
    import uvicorn
    # 加入 timeout_keep_alive 增加穩定度
    uvicorn.run(app, host="0.0.0.0", port=8000, timeout_keep_alive=600)