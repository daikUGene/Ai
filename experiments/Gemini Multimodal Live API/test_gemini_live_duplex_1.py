import asyncio
import base64
import pyaudio
from google import genai

FORMAT = pyaudio.paInt16
CHANNELS = 1
SEND_SAMPLE_RATE = 16000
RECEIVE_SAMPLE_RATE = 24000
MIC_CHUNK_SIZE = 1024
PLAYBACK_CHUNK_SIZE = 2400


async def main() -> None:
  client = genai.Client(http_options={"api_version": "v1beta"})
  pya = pyaudio.PyAudio()
  mic_stream = None
  speaker_stream = None

  interaction = await client.aio.interactions.create(
      model="gemini-live-duplex-1",
      input="",
      input_mode="silent",
      store=False,
      system_instruction="You are a helpful, concise voice assistant.",
      generation_config={
          "thinking_level": "low",
          "speech_config": [{"voice": "Fola", "language": "en-US"}],
          "audio_config": {
              "input_stream": "audio/pcm;rate=16000",
              "vad_mode": "auto",
          },
      },
      api_version="v1beta",
  )

  async with client.aio.interactions.connect(
      interaction.id, api_version="v1beta"
  ) as session:
    stop_sending = asyncio.Event()
    mic_queue: asyncio.Queue[bytes] = asyncio.Queue(maxsize=25)
    playback_queue: asyncio.Queue[bytes] = asyncio.Queue(maxsize=25)

    try:
      mic_info = pya.get_default_input_device_info()
      mic_stream = await asyncio.to_thread(
          pya.open,
          format=FORMAT,
          channels=CHANNELS,
          rate=SEND_SAMPLE_RATE,
          input=True,
          input_device_index=mic_info["index"],
          frames_per_buffer=MIC_CHUNK_SIZE,
      )
      speaker_stream = await asyncio.to_thread(
          pya.open,
          format=FORMAT,
          channels=CHANNELS,
          rate=RECEIVE_SAMPLE_RATE,
          output=True,
          frames_per_buffer=PLAYBACK_CHUNK_SIZE,
      )
    except Exception as exc:
      pya.terminate()
      raise RuntimeError(
          "マイクまたはスピーカーを初期化できませんでした。"
      ) from exc

    async def capture_microphone() -> None:
      while not stop_sending.is_set():
        chunk = await asyncio.to_thread(
            mic_stream.read,
            MIC_CHUNK_SIZE,
            exception_on_overflow=False,
        )
        if mic_queue.full():
          mic_queue.get_nowait()
          mic_queue.task_done()
        await mic_queue.put(chunk)

    async def send_audio() -> None:
      while not stop_sending.is_set():
        chunk = await mic_queue.get()
        mic_queue.task_done()
        if stop_sending.is_set():
          break
        await session.send({
            "event_type": "input.audio.append",
            "data": base64.b64encode(chunk).decode("ascii"),
        })

    async def receive_events() -> None:
      transcripts: dict[str, tuple[str, list[str]]] = {}
      try:
        async for event in session.receive():
          if event.event_type == "output.audio.append" and event.data:
            await playback_queue.put(base64.b64decode(event.data))
          elif event.event_type == "output.transcript.start":
            transcripts[event.transcript_id] = (
                getattr(event, "source", "model") or "model",
                [],
            )
          elif (
              event.event_type == "output.transcript.delta"
              and getattr(event, "transcription_type", None) != "interim"
              and getattr(event, "text", None)
          ):
            if event.transcript_id in transcripts:
              transcripts[event.transcript_id][1].append(event.text)
          elif event.event_type == "output.transcript.stop":
            entry = transcripts.pop(event.transcript_id, None)
            if entry:
              print(f"[{entry[0]}] {''.join(entry[1])}")
          elif event.event_type == "interaction.completed":
            break
          elif event.event_type == "error":
            print("Server error:", event)
            break
      finally:
        stop_sending.set()

    async def play_audio() -> None:
      while not stop_sending.is_set():
        chunk = await playback_queue.get()
        try:
          await asyncio.to_thread(speaker_stream.write, chunk)
        finally:
          playback_queue.task_done()

    mic_stream.start_stream()
    speaker_stream.start_stream()
    print("マイクから話しかけてください。終了するには Ctrl+C を押してください。")

    capture = asyncio.create_task(capture_microphone())
    sender = asyncio.create_task(send_audio())
    receiver = asyncio.create_task(receive_events())
    player = asyncio.create_task(play_audio())

    try:
      await asyncio.gather(capture, sender, receiver, player)
    except asyncio.CancelledError:
      pass
    except KeyboardInterrupt:
      pass
    finally:
      stop_sending.set()
      for task in (capture, sender, receiver, player):
        if not task.done():
          task.cancel()
      await asyncio.gather(
          capture,
          sender,
          receiver,
          player,
          return_exceptions=True,
      )
      if mic_stream.is_active():
        mic_stream.stop_stream()
      mic_stream.close()
      if speaker_stream.is_active():
        speaker_stream.stop_stream()
      speaker_stream.close()
      pya.terminate()


if __name__ == "__main__":
  try:
    asyncio.run(main())
  except KeyboardInterrupt:
    print("\n対話を終了します。")
