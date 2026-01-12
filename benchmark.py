import requests
import json
from datetime import datetime
import time

# Configuration
OLLAMA_URL = "http://127.0.0.1:11434/api/generate"
MODEL = "mistral"
PROMPTS_FILE = "prompts.txt"
OUTPUT_FILE = "benchmark_results.json"
NUM_RUNS = 5

def read_prompts(filename):
    """Read prompts from text file (one per line)"""
    with open(filename, 'r') as f:
        prompts = [line.strip() for line in f if line.strip()]
    return prompts

def query_ollama(prompt):
    """Send a prompt to Ollama and get response"""
    payload = {
        "model": MODEL,
        "prompt": prompt,
        "stream": False
    }
    
    try:
        response = requests.post(OLLAMA_URL, json=payload)
        response.raise_for_status()
        result = response.json()
        return result.get("response", "")
    except requests.exceptions.RequestException as e:
        print(f"Error querying Ollama: {e}")
        return None

def run_benchmark():
    """Run prompts NUM_RUNS times and save results"""
    prompts = read_prompts(PROMPTS_FILE)
    
    if not prompts:
        print(f"No prompts found in {PROMPTS_FILE}")
        return
    
    print(f"Loaded {len(prompts)} prompts")
    print(f"Running {NUM_RUNS} iterations...")
    print(f"Total requests: {len(prompts) * NUM_RUNS}\n")
    
    results = []
    start_time = datetime.now()
    request_count = 0
    
    for run_num in range(1, NUM_RUNS + 1):
        print(f"Run {run_num}/{NUM_RUNS}", end="\r")
        
        for prompt_idx, prompt in enumerate(prompts):
            response = query_ollama(prompt)
            request_count += 1
            
            if response is not None:
                result_entry = {
                    "run": run_num,
                    "prompt_index": prompt_idx,
                    "prompt": prompt,
                    "response": response,
                    "timestamp": datetime.now().isoformat()
                }
                results.append(result_entry)
            else:
                print(f"\nFailed at run {run_num}, prompt {prompt_idx}")
                break
    
    # Save results to JSON
    with open(OUTPUT_FILE, 'w') as f:
        json.dump(results, f, indent=2)
    
    end_time = datetime.now()
    elapsed = end_time - start_time
    
    print(f"\n\nBenchmark complete!")
    print(f"Total requests: {request_count}")
    print(f"Total time: {elapsed}")
    print(f"Time per request: {elapsed.total_seconds() / request_count:.2f}s")
    print(f"Results saved to {OUTPUT_FILE}")

if __name__ == "__main__":
    run_benchmark()