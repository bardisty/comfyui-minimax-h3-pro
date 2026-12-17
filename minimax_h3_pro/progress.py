"""Live stage text for long-running nodes. web/run_info.js shows it in the node's run text box while the node runs,
and the node's report replaces it when the node finishes, so a long run says what it is doing instead of looking
stuck. A node lists io.Hidden.unique_id in its schema's hidden inputs to know where the text goes."""

import logging

EVENT = "minimax_h3_pro.progress"


def say(node, text):
    """Show text on the running node `node` (the node class, whose hidden inputs hold its unique id). Never fails:
    without a server (tests) or a node id there is nowhere to show it."""
    node_id = getattr(getattr(node, "hidden", None), "unique_id", None)
    if node_id is None:
        return
    try:
        from server import PromptServer
        PromptServer.instance.send_sync(EVENT, {"node": str(node_id), "text": text})
    except Exception as e:   # a status line is never worth failing a run over
        logging.debug("MiniMax H3 Pro: progress text not sent: %s", e)
