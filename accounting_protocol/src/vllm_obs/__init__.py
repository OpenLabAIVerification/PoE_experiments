"""Observation of a real vLLM engine for the accounting study: the tracing run (scripts/vllm_trace_v1.py).

vLLM is observed, not changed: per-step hooks around the scheduler and the model runner's execute_model only.
"""
