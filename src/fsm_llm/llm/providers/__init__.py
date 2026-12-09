"""Provider implementations of the LLM layer.

``litellm``: ``LiteLLMInterface`` and the one ``import litellm``; ``request``: the provider
request builder; ``call`` and ``send``: the non-streaming call and what surrounds a send;
``embedder``: ``LiteLLMEmbedder``. This ``__init__`` imports nothing: a patch target is the
module that performs the lookup, never this package.
"""
