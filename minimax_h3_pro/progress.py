"""Live stage text for long-running nodes. web/run_info.js shows it in the node's run text box while the node runs,
and the node's report replaces it when the node finishes, so a long run says what it is doing instead of looking
stuck. A node lists io.Hidden.unique_id in its schema's hidden inputs to know where the text goes, and
io.Hidden.extra_pnginfo so the text names the workflow that queued the run: the page shows it only while that
workflow is open, never on a same-numbered node in another tab. It goes only to the browser that queued the run, the
way ComfyUI sends its own progress, along with the prompt id, so the page can tell the run stopped or failed. A run
queued without a browser (over the API) shows no stages, as it gets no reports either."""

import logging

EVENT = "minimax_h3_pro.progress"


def _workflow_id(extra_pnginfo):
    """the queued workflow's id (its graph id), or None for a prompt queued without a workflow, as over the API"""
    workflow = extra_pnginfo.get("workflow") if isinstance(extra_pnginfo, dict) else None
    workflow_id = workflow.get("id") if isinstance(workflow, dict) else None
    return workflow_id if isinstance(workflow_id, str) and workflow_id else None


def say(node, text):
    """Show text on the running node `node` (the node class, whose hidden inputs hold its unique id). Never fails:
    without a server (tests), a node id or a browser that queued the run there is nowhere to show it."""
    hidden = getattr(node, "hidden", None)
    node_id = getattr(hidden, "unique_id", None)
    if node_id is None:
        return
    try:
        from server import PromptServer
        server = PromptServer.instance
        client_id = getattr(server, "client_id", None)
        if client_id is None:
            return
        data = {"node": str(node_id), "text": text}
        prompt_id = getattr(server, "last_prompt_id", None)
        if prompt_id:
            data["prompt_id"] = prompt_id
        workflow_id = _workflow_id(getattr(hidden, "extra_pnginfo", None))
        if workflow_id:
            data["workflow_id"] = workflow_id
        server.send_sync(EVENT, data, client_id)
    except Exception as e:   # a status line is never worth failing a run over
        logging.debug("MiniMax H3 Pro: progress text not sent: %s", e)
