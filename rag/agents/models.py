import os

def model():
    provider = os.getenv("RAG_PROVIDER", "bedrock")
    if provider == "bedrock":
        from langchain_aws import ChatBedrockConverse
        return ChatBedrockConverse(model=os.environ["BEDROCK_MODEL_ID"],
                                   region_name=os.getenv("AWS_REGION", "eu-central-1"),
                                   temperature=0, max_tokens=1200)
    if provider == "openai":
        from langchain_openai import ChatOpenAI
        return ChatOpenAI(model=os.getenv("RAG_MODEL", "gpt-4o-mini"),
                          temperature=0, timeout=30, max_retries=1)
    raise ValueError("Unsupported RAG_PROVIDER")

