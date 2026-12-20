from google.genai.types import HttpOptions, HttpRetryOptions
from langchain_google_genai import GoogleGenerativeAIEmbeddings


class TimedEmbeddings(GoogleGenerativeAIEmbeddings):
    # In langchain-google-genai 4.2.5 request_options is declared but unused.
    # Pass HTTP settings on the actual Google embed request (milliseconds).
    def _build_config(self, **kwargs):
        config = super()._build_config(**kwargs)
        config.http_options = HttpOptions(timeout=15000, retry_options=HttpRetryOptions(attempts=1))
        return config
