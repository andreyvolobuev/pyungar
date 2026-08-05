"""Browser UI for playing a human against the DeepStack bot.

Runs as its own process next to bot_server.py and talks to it over the same
public HTTP protocol any client would use. Nothing here touches the solver,
the networks or bot_service — the UI owns the game, the bot owns the thinking.
"""
