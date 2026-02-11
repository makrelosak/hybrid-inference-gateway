from fastapi import FastAPI, Depends, HTTPException, Query, BackgroundTasks
from pydantic import BaseModel, model_validator
from typing import AsyncGenerator, Optional, List, Dict
import asyncio
import httpx
import random
import redis.asyncio as redis
import os
import time
from contextlib import asynccontextmanager

limit = asyncio.Semaphore(3)

class TaskRequest(BaseModel):
    id: int
    prompt: str
    provider: str

DEFAULT_PROVIDER_MODE = os.getenv("DEFAULT_PROVIDER_MODE", "CLOUD") # CLOUD or LOCAL
REDIS_URL = os.getenv("REDIS_URL", "redis://localhost:6379")
db = redis.from_url(REDIS_URL, decode_responses=True)

#****Background recovery: checks Redis for unfinished tasks on startup****
@asynccontextmanager
async def lifespan(app: FastAPI):
    print("Lifespan start") 
    
    try:
        print("Checking Redis connection...")
        await db.ping()
        print("Redis connected !!! ")
        
        print("Checkinf for Zombie taskss...")
        pending_ids = await db.sdiff("all_tasks", "finished_tasks")
        print(f" Found {len(pending_ids)} pending tasks")

        for tid in pending_ids:
            task_data = await db.hgetall(f"ID{tid}")
            if task_data:
                print(f"Restarting task ID: {tid}")
                recovered_task = TaskRequest(
                    id=int(tid), 
                    prompt=task_data.get("prompt", "")
                )
                asyncio.create_task(process_task(recovered_task, limit))

    except Exception as e:
        print(f"XXXX Lifespan error: {type(e).__name__}: {e}")

    yield
    print("CLOSING LIFESPAN WITH THE APP")

app = FastAPI(lifespan=lifespan)

async def get_ai_response(prompt: str):
        API_URL = "https://router.huggingface.co/v1/chat/completions"
        headers = {"Authorization": f"Bearer {os.environ['HF_TOKEN']}"}
        payload = {
            "messages": [
                {
                    "role": "user",
                    "content": prompt
                }
            ],
            "model": "openai/gpt-oss-120b:fastest",
        }
        async with httpx.AsyncClient() as client:
            response = await client.post(API_URL, headers=headers, json=payload, timeout=5.0)
            return response.json()["choices"][0]["message"]["content"]


# Main worker logic: handles external API calls and updates task state

async def process_task(task: TaskRequest, limit: asyncio.Semaphore):
    if task.provider == "":
        task.provider = DEFAULT_PROVIDER_MODE

    async with limit:
            print("Processing task ID: ", task.id)
            await db.hset(f"T{task.id}", mapping={"status": "processing", "prompt": task.prompt, "provider:": task.provider})
            retries = 0 
            #Just simulating for now a task taking too long
            print(f"⏳ Starting hard task {task.id}...")
            await asyncio.sleep(10)
            while True:    
                try:
                    retries +=1
                    #Simulating GPU failure - less than 2 means GPU failed or got disconnected, just for testing purpose
                    value = random.randint(0,10)
                    print(value)
                    if value < 2:
                        raise Exception("GPU disconnected")
                    
                    else:
                        response = await get_ai_response(task.prompt)
                        print(f"✅ Task {task.id} saved to Redis")
                        await db.hset(f"T{task.id}", mapping={"status": "Completed", "prompt": task.prompt, "response": response})
                        await db.sadd("finished_tasks", task.id)
                        break
                except Exception as e:
                    print(f"GPU disconnected, processing failed: {e}")
                    await asyncio.sleep(2*retries)
                    if retries> 3:
                        await db.hset(f"T{task.id}", mapping={"status": "Failed", "prompt": task.prompt, "response":  f"Failed after {retries} attempts, last error: {e} "})
                        break


@app.post('/api/submit-task')
async def submit_task(task: TaskRequest):
    try: 
        await db.sadd("all_tasks", task.id)
        await db.hset(f"T{task.id}", mapping={
            "status": "queued", 
            "prompt": task.prompt
        })
        
        asyncio.create_task(process_task(task, limit))
        
        return {"status": "Task sent successfully", "task_id": task.id}
    except Exception as e: 
        print(f"XXX ERROR : {e}")
        raise HTTPException(status_code=400, detail="Error sending request")
    
    
@app.get("/api/results")
async def get_results():
    try:
        tasks_set = await db.smembers("finished_tasks")
        return {"Finished_tasks": list(tasks_set)}
    except Exception as e:
        print(e)
    
@app.get("/api/results/{task_id}")
async def get_results(task_id: int):
    try:
        tasks_set = await db.hgetall(f"T{task_id}")
        return tasks_set
    except Exception as e:
        print(e)
        return "Not Found"

@app.get("/api/stats")
async def get_stats():
    tasks_set = await db.smembers("finished_tasks")
    running_count = 3 - limit._value
    return {
    "Completed_tasks":  len(tasks_set),
    "currently_running": running_count,
    "max_capacity": 3}