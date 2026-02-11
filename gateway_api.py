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
    provider: str = "CLOUD"
    model: str = "tinyllama"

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
                asyncio.create_task(process_task(recovered_task, recovered_task.model, limit))

    except Exception as e:
        print(f"XXXX Lifespan error: {type(e).__name__}: {e}")

    yield
    print("CLOSING LIFESPAN WITH THE APP")

app = FastAPI(lifespan=lifespan)

async def get_ai_cloud_response(prompt: str, model: str):
        API_URL = "https://router.huggingface.co/v1/chat/completions"
        headers = {"Authorization": f"Bearer {os.environ['HF_TOKEN']}"}
        payload = {
            "messages": [
                {
                    "role": "user",
                    "content": prompt
                }
            ],
            "model": model #"openai/gpt-oss-120b:fastest"
        }
        async with httpx.AsyncClient() as client:
            response = await client.post(API_URL, headers=headers, json=payload, timeout=5.0)
            return response.json()["choices"][0]["message"]["content"]


async def get_ai_local_response(prompt: str, model: str):
        LOCAL_URL = "http://ollama-local:11434/api/generate"
        payload = {
                    "model": model,#"tinyllama"
                    "prompt": prompt,
                    "stream": False
            }
        async with httpx.AsyncClient() as client:
            try:
                response = await client.post(LOCAL_URL, json=payload, timeout=120.0)
                if response.status_code == 404:
                    return f"Error: Model '{model}' not found in Ollama. Please pull it first."
                response.raise_for_status()
                result = response.json()
                return result.get("response", "No output from model.")
            
            except httpx.ConnectError:
                return "Error: Could not connect to Ollama. Is the container running?"
            except Exception as e:
                return f"Local inference error: {str(e)}"


# Main worker logic: handles external API calls and updates task state

async def process_task(task: TaskRequest, model: str, limit: asyncio.Semaphore):
    if task.provider == "":
        task.provider = DEFAULT_PROVIDER_MODE

    async with limit:
            retries = 0 
            if task.provider == "LOCAL":
                inference_func =  get_ai_local_response
                current_status = "processing_local"
            else:
                inference_func = get_ai_cloud_response
                current_status = "processing_cloud"    
            while True:
                try:
                    print(f"Processing {task.provider} - task ID:  {task.id}")
                    await db.hset(f"T{task.id}", 
                                   mapping={"status": current_status, "prompt": task.prompt, "provider": task.provider})
                    print(f"Task T{task.id} saved to redis")
                    response = await inference_func(task.prompt, model)
                    await db.hset(f"T{task.id}", 
                                   mapping={"status": "finished", "prompt": task.prompt, "provider": task.provider, "response": response})
                     
                    await db.sadd(f"finished_tasks", f"T{task.id}")
                    print(f"Task T{task.id}  finished")
                    break
                except Exception as e:
                    if retries > 3: 
                        print("Task failed after 3 attempts... ")
                        print(e)
                        await db.hset(f"T{task.id}", mapping={"status": "failed", "prompt": task.prompt, "provider": task.provider})
                        break
                    retries += 1 

@app.post('/api/submit-task')
async def submit_task(task: TaskRequest):
    try: 
        await db.sadd("all_tasks", task.id)
        await db.hset(f"T{task.id}", mapping={
            "status": "queued", 
            "prompt": task.prompt
        })
        
        asyncio.create_task(process_task(task, task.model,limit))
        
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