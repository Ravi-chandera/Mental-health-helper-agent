"""Example script to run the Cerina Protocol Foundry agent via FastAPI."""

import asyncio
import json
import uuid
from datetime import datetime
import sys
import os
import aiohttp

# Import for direct agent access (fallback)
from ai_layer.agent import get_foundry_graph
from langchain_core.messages import HumanMessage
from ai_layer.utils.langfuse_tracing import get_langfuse_handler, start_langfuse_trace
from ai_layer.utils.app_logger import end_run_logger, get_logger, start_run_logger


async def run_example_via_api(api_url="http://localhost:8001"):
    """Run an example CBT exercise generation via FastAPI endpoint."""

    # Example user request
    user_request = "Create an exposure hierarchy for social anxiety related to public speaking."
    chat_id = f"example-{uuid.uuid4().hex[:8]}"

    _, log_file = start_run_logger(question_id=chat_id, chat_id=chat_id)
    logger = get_logger("example.api")
    log = logger.info
    try:
        log("Logging to %s", log_file)

        log("="*70)
        log("AGENT START - VIA FASTAPI")
        log("="*70)
        log(f"\nUser Request: {user_request}\n")

        request_data = {
            "message": user_request,
            "chat_id": chat_id,
            "action": "process"
        }

        log("Sending request to FastAPI endpoint...\n")

        async with aiohttp.ClientSession() as session:
            async with session.post(f"{api_url}/api/chat", json=request_data) as response:
                if response.status != 200:
                    log(f"Error: HTTP {response.status}")
                    return

                # Stream and process NDJSON responses
                async for line in response.content:
                    line = line.decode('utf-8').strip()
                    if not line:
                        continue

                    try:
                        data = json.loads(line)

                        # Print agent progress updates
                        if not data.get('done', False):
                            log(f"[STREAM] {data.get('agent_name', 'Unknown')}: {data.get('content', '')}")
                        else:
                            log("\n[FINAL RESULT]")
                            log("="*70)
                            if data.get('final_markdown'):
                                log(data['final_markdown'])
                            log("="*70)

                    except json.JSONDecodeError:
                        continue

        log("\n" + "="*70)
        log("Workflow Complete via API!")
        log("="*70)

    except Exception as e:
        logger.exception("Error connecting to API", extra={"api_url": api_url})
        log("Make sure the FastAPI server is running on port 8000")
    finally:
        end_run_logger()


def run_sync_example(api_url="http://localhost:8001", use_sync_endpoint=False):
    """Synchronous version for easier testing - via FastAPI."""
    user_request = "Create a cognitive restructuring exercise for social anxiety"
    chat_id = f"example-sync-{uuid.uuid4().hex[:8]}"
    endpoint_type = "sync endpoint" if use_sync_endpoint else "streaming endpoint"

    _, log_file = start_run_logger(question_id=chat_id, chat_id=chat_id)
    logger = get_logger("example.sync")
    log = logger.info

    try:
        log("Logging to %s", log_file)
        log("="*70)
        log(f"CERINA PROTOCOL FOUNDRY - CBT Exercise Generation (via {endpoint_type})")
        log("="*70)
        log(f"\nUser Request: {user_request}\n")

        import requests

        request_data = {
            "message": user_request,
            "chat_id": chat_id,
            "action": "process"
        }

        endpoint = f"{api_url}/api/chat/sync" if use_sync_endpoint else f"{api_url}/api/chat"
        log(f"Sending request to {endpoint_type}...\n")

        if use_sync_endpoint:
            response = requests.post(endpoint, json=request_data)
            if response.status_code != 200:
                log(f"Error: HTTP {response.status_code}")
                log(response.text)
                return

            data = response.json()
            if data.get('success'):
                log("Agent Progress:")
                for progress in data.get('agent_progress', []):
                    log(f"  - {progress['agent'].title()}: {progress['timestamp']}")

                log("\n[FINAL RESULT]")
                log("="*70)
                log(data.get('content', 'No content'))
                log("="*70)

                log("\nMetrics:")
                log(f"  Safety Score: {data.get('safety_score', 0.0):.2f}")
                log(f"  Clinical Score: {data.get('clinical_score', 0.0):.2f}")
                empathy_score = data.get('empathy_score')
                if empathy_score is not None:
                    log(f"  Empathy Score: {empathy_score:.2f}")
                log(f"  Iterations: {data.get('iteration_count', 0)}")
            else:
                log(f"Error: {data.get('error', 'Unknown error')}")
        else:
            with requests.post(endpoint, json=request_data, stream=True) as response:
                if response.status_code != 200:
                    log(f"Error: HTTP {response.status_code}")
                    return

                for line in response.iter_lines():
                    if line:
                        line = line.decode('utf-8')
                        try:
                            data = json.loads(line)

                            if not data.get('done', False):
                                log(f"[STREAM] {data.get('agent_name', 'Unknown')}: {data.get('content', '')}")
                            else:
                                log("\n[FINAL RESULT]")
                                log("="*70)
                                if data.get('final_markdown'):
                                    log(data['final_markdown'])
                                log("="*70)

                        except json.JSONDecodeError:
                            continue

        log("\n" + "="*70)
        log("Workflow Complete via API!")
        log("="*70)

    except ImportError:
        log("requests library not available. Install with: pip install requests")
    except Exception as e:
        logger.exception("Error connecting to API", extra={"api_url": api_url})
        log("Make sure the FastAPI server is running on port 8000")
    finally:
        end_run_logger()


# Fallback functions that call agents directly (for development/testing)
async def run_example_direct():
    """Run an example CBT exercise generation directly (bypassing API)."""

    # Example user request
    user_request = "Create an exposure hierarchy for social anxiety related to public speaking."
    run_label = f"direct-{uuid.uuid4().hex[:8]}"

    _, log_file = start_run_logger(question_id=run_label, chat_id=run_label)
    logger = get_logger("example.direct")
    log = logger.info
    print = log  # noqa: A001 - intentional shadowing to reroute to logger

    try:
        log("Logging to %s", log_file)
        print("="*70)
        print("AGENT START - DIRECT CALL")
        print("="*70)
        print(f"\nUser Request: {user_request}\n")

        # Get graph instance
        foundry_graph = await get_foundry_graph("foundry_example_async.db")

        # Initialize state
        # Use hex form (32 lowercase hex chars) for Langfuse trace id requirement
        query_id = uuid.uuid4().hex
        created_at = datetime.now().isoformat()

        initial_state = {
            "user_request": user_request,
            "current_draft": "",
            "draft_version": 0,
            "scratchpad": "",
            "scratchpad_entries": [],
            "revision_checklist": [],
            "critic_followup_target": None,
            "critic_followup_questions": [],
            "safety_score": 0.0,
            "clinical_score": 0.0,
            "empathy_score": None,
            "max_iterations": 6,
            "iteration_count": 0,
            "draft_history": [],
            "next_agent": "",
            "is_complete": False,
            "human_feedback": "",
            "human_approved": False,
            "needs_debate": False,
            "debate_round": 0,
            "max_debate_rounds": 2,
            "debate_summary": "",
            "query_id": query_id,
            "created_at": created_at,
            "completed_at": None,
            "messages": [HumanMessage(content=user_request)],
        }

        # Create a unique thread ID so previous runs aren't resumed from the checkpointer
        thread_id = query_id
        langfuse_handler = get_langfuse_handler()
        config = {"configurable": {"thread_id": thread_id}, "callbacks": [langfuse_handler]}

        # Run the graph
        print("Executing workflow...\n")

        final_state = None
        with start_langfuse_trace(query_id, "cerina-foundry-run", user_request) as span:
            async for state in foundry_graph.astream(initial_state, config):
                # Print updates as they happen
                if "supervisor" in state:
                    print(f"[STATE UPDATE] Supervisor routing decision made")
                if "draftsman" in state:
                    print(f"[STATE UPDATE] Draftsman created/revised draft")
                if "safety_guardian" in state:
                    print(f"[STATE UPDATE] Safety Guardian completed analysis")
                if "clinical_critic" in state:
                    print(f"[STATE UPDATE] Clinical Critic completed analysis")
                if "human_review" in state:
                    final_state = state["human_review"]
                    print(f"[STATE UPDATE] Human review checkpoint reached")

            # attach final output to trace
            if final_state:
                span.update_trace(output=final_state.get("current_draft", ""))

        # Display final results
        if final_state:
            print("\n" + "="*70)
            print("FINAL RESULTS")
            print("="*70)
            print(f"\nFinal Draft (Version {final_state.get('draft_version', 1)}):")
            print("-" * 70)
            print(final_state.get('current_draft', 'No draft generated'))
            print("-" * 70)

            print(f"\nMetrics:")
            print(f"  Safety Score: {final_state.get('safety_score', 0.0):.2f}")
            print(f"  Clinical Score: {final_state.get('clinical_score', 0.0):.2f}")
            empathy_score = final_state.get('empathy_score')
            if empathy_score is not None:
                print(f"  Empathy Score: {empathy_score:.2f}")
            print(f"  Total Iterations: {final_state.get('iteration_count', 0)}")
            print(f"  Human Approved: {final_state.get('human_approved', False)}")
            if final_state.get('query_id'):
                print(f"  Query ID: {final_state.get('query_id')}")

            print(f"\nScratchpad (Agent Communications):")
            print("-" * 70)
            print(final_state.get('scratchpad', 'No scratchpad entries'))
            print("-" * 70)

            if final_state.get('draft_history'):
                print(f"\nDraft History: {len(final_state['draft_history'])} previous versions")

        print("\n" + "="*70)
        print("Workflow Complete!")
        print("="*70)
    finally:
        end_run_logger()


def run_sync_example_direct():
    """Synchronous version for easier testing - direct agent call."""
    user_request = "Create a cognitive restructuring exercise for social anxiety"
    run_label = f"sync-direct-{uuid.uuid4().hex[:8]}"
    _, log_file = start_run_logger(question_id=run_label, chat_id=run_label)
    logger = get_logger("example.direct.sync")
    log = logger.info
    print = log  # noqa: A001

    try:
        log("Logging to %s", log_file)
        print("="*70)
        print("CERINA PROTOCOL FOUNDRY - CBT Exercise Generation (Direct)")
        print("="*70)
        print(f"\nUser Request: {user_request}\n")

        foundry_graph = asyncio.run(get_foundry_graph("foundry_example.db"))

        query_id = uuid.uuid4().hex
        created_at = datetime.now().isoformat()

        initial_state = {
            "user_request": user_request,
            "current_draft": "",
            "draft_version": 0,
            "scratchpad": "",
            "scratchpad_entries": [],
            "revision_checklist": [],
            "critic_followup_target": None,
            "critic_followup_questions": [],
            "safety_score": 0.0,
            "clinical_score": 0.0,
            "empathy_score": None,
            "max_iterations": 6,
            "iteration_count": 0,
            "draft_history": [],
            "next_agent": "",
            "is_complete": False,
            "human_feedback": "",
            "human_approved": False,
            "needs_debate": False,
            "debate_round": 0,
            "max_debate_rounds": 2,
            "debate_summary": "",
            "query_id": query_id,
            "created_at": created_at,
            "completed_at": None,
            "messages": [HumanMessage(content=user_request)],
        }

        thread_id = query_id
        langfuse_handler = get_langfuse_handler()
        config = {"configurable": {"thread_id": thread_id}, "callbacks": [langfuse_handler]}

        final_state = None
        with start_langfuse_trace(query_id, "cerina-foundry-run", user_request) as span:
            for state in foundry_graph.stream(initial_state, config):
                if "human_review" in state:
                    final_state = state["human_review"]

            if final_state:
                span.update_trace(output=final_state.get("current_draft", ""))

        if final_state:
            print("\n" + "="*70)
            print("FINAL CBT EXERCISE")
            print("="*70)
            print(f"\n{final_state.get('current_draft', 'No draft')}\n")
            empathy_score = final_state.get('empathy_score')
            empathy_str = f"{empathy_score:.2f}" if empathy_score is not None else "N/A"
            print(
                f"Safety: {final_state.get('safety_score', 0.0):.2f} | "
                f"Clinical: {final_state.get('clinical_score', 0.0):.2f} | "
                f"Empathy: {empathy_str} | "
                f"Iterations: {final_state.get('iteration_count', 0)}"
            )
            print("="*70)
    finally:
        end_run_logger()


if __name__ == "__main__":
    logger = get_logger("example.main")
    log = logger.info
    log("Choose an execution mode:")
    log("1. Streaming API (default) - shows real-time agent progress")
    log("2. Sync API - returns final result only")
    log("3. Direct agent call (no API)")
    log("")

    # Run streaming API example (shows real-time agent progress)
    run_sync_example(use_sync_endpoint=False)

    # Uncomment to run sync API example:
    # run_sync_example(use_sync_endpoint=True)

    # Uncomment to run async version via API:
    # asyncio.run(run_example_via_api())

    # Uncomment these lines to run DIRECT agent calls (bypassing API):
    # run_sync_example_direct()
    # asyncio.run(run_example_direct())

