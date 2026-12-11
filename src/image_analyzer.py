from openai import APIError, AsyncOpenAI


class ImageAnalysisError(RuntimeError):
    pass


class ImageAnalyzer:
    def __init__(self, client: AsyncOpenAI, model: str = "gpt-6.1-sol") -> None:
        self._client = client
        self._model = model

    async def analyze(self, question: str, image_data_url: str) -> str:
        prompt = (
            "画像を確認し、ユーザーの質問に日本語で簡潔に答えてください。"
            "画像から確認できないことは推測せず、その旨を伝えてください。\n"
            f"ユーザーの発話: {question or 'この画像に何が見えるか説明してください。'}"
        )
        try:
            response = await self._client.responses.create(
                model=self._model,
                max_output_tokens=200,
                input=[
                    {
                        "role": "user",
                        "content": [
                            {"type": "input_text", "text": prompt},
                            {
                                "type": "input_image",
                                "image_url": image_data_url,
                                "detail": "auto",
                            },
                        ],
                    }
                ],
            )
        except APIError as error:
            raise ImageAnalysisError("The image analysis request failed") from error

        answer = response.output_text.strip()
        if not answer:
            raise ImageAnalysisError("The image analysis returned no text")
        return answer
