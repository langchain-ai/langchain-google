# langchain-google-vertexai

[![PyPI - Version](https://img.shields.io/pypi/v/langchain-google-vertexai?label=%20)](https://pypi.org/project/langchain-google-vertexai/#history)
[![PyPI - License](https://img.shields.io/pypi/l/langchain-google-vertexai)](https://opensource.org/licenses/MIT)
[![PyPI - Downloads](https://img.shields.io/pepy/dt/langchain-google-vertexai)](https://pypistats.org/packages/langchain-google-vertexai)
[![Twitter](https://img.shields.io/twitter/url/https/twitter.com/langchainai.svg?style=social&label=Follow%20%40LangChainAI)](https://twitter.com/langchainai)

Looking for the JS/TS version? Check out [LangChain.js](https://github.com/langchain-ai/langchainjs).

This package contains the LangChain integrations for Google Cloud generative models via the [Vertex AI Platform](https://cloud.google.com/vertex-ai).

## Quick Install

```bash
pip install langchain-google-vertexai
```

## 1M-token context window

Claude Sonnet 4.5 on Vertex AI supports a 1M-token context window when the
`context-1m-2025-08-07` Anthropic beta header is supplied. Pass the header through
`additional_headers`:

```python
from langchain_google_vertexai.model_garden import ChatAnthropicVertex

llm = ChatAnthropicVertex(
    model_name="claude-sonnet-4-5@20250929",
    project="your-project-id",
    location="us-east5",
    additional_headers={"anthropic-beta": "context-1m-2025-08-07"},
)

response = llm.invoke("...")
```

Alternatively, pass the beta per request:

```python
response = llm.invoke("...", betas=["context-1m-2025-08-07"])
```

Requests that exceed the model's default context window can fail with a `413` error
unless the beta is enabled. The feature is a beta, so check the links below for the
current availability and terms.

See the [ChatAnthropic documentation](https://docs.langchain.com/oss/python/integrations/chat/anthropic)
for the equivalent Anthropic API usage, and Anthropic's [context window documentation](https://docs.claude.com/en/docs/build-with-claude/context-windows#1m-token-context-window)
for details of the beta.

## 📖 Documentation

For full documentation, see the [API reference](https://reference.langchain.com/python/integrations/langchain_google_vertexai/). For conceptual guides, tutorials, and examples on using these classes, see the [LangChain Docs](https://docs.langchain.com/oss/python/integrations/providers/google#google-cloud).

## 📕 Releases & Versioning

See our [Releases](https://docs.langchain.com/oss/python/release-policy) and [Versioning](https://docs.langchain.com/oss/python/versioning) policies.

## 💁 Contributing

As an open-source project in a rapidly developing field, we are extremely open to contributions, whether it be in the form of a new feature, improved infrastructure, or better documentation.

For detailed information on how to contribute, see the [Contributing Guide](https://docs.langchain.com/oss/python/contributing/overview).
