import os
import asyncio
import base64
import json
import uuid
import logging
import pyaudio
from pathlib import Path
from enum import Enum
from dotenv import load_dotenv
from aws_sdk_bedrock_runtime.client import BedrockRuntimeClient, InvokeModelWithBidirectionalStreamOperationInput
from aws_sdk_bedrock_runtime.models import InvokeModelWithBidirectionalStreamInputChunk, BidirectionalInputPayloadPart
from aws_sdk_bedrock_runtime.config import Config
from smithy_aws_core.identity.environment import EnvironmentCredentialsResolver

# Load environment variables from .env file
load_dotenv()

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

# Audio configuration
INPUT_SAMPLE_RATE = 16000
OUTPUT_SAMPLE_RATE = 24000
CHANNELS = 1
FORMAT = pyaudio.paInt16
CHUNK_SIZE = 2048  # Increased for smoother capture


class StreamState(Enum):
    IDLE = "idle"
    ACTIVE = "active"
    RECONNECTING = "reconnecting"
    FAILED = "failed"


class SimpleNovaSonic:
    def __init__(self, 
                 model_id='amazon.nova-sonic-v1:0', 
                 region='us-east-1',
                 voice_id='matthew',
                 temperature=0.7,
                 max_tokens=1024):
        self.model_id = model_id
        self.region = region
        self.voice_id = voice_id
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.client = None
        self.stream = None
        self.response = None
        self.is_active = False
        self.prompt_name = str(uuid.uuid4())
        self.content_name = str(uuid.uuid4())
        self.audio_content_name = str(uuid.uuid4())
        self.audio_queue = asyncio.Queue(maxsize=50)  # Limit queue size
        self.role = None
        self.display_assistant_text = False
        self.conversation_history = []
        
        # Retry and reconnection settings
        self.max_retries = 3
        self.retry_delay = 2
        self.current_retry = 0
        self.stream_state = StreamState.IDLE
        self.audio_input_active = False
        self.reconnect_event = asyncio.Event()

    def _validate_credentials(self):
        """Check if AWS credentials are available."""
        # Check environment variables
        has_env_creds = (
            os.getenv('AWS_ACCESS_KEY_ID') and 
            os.getenv('AWS_SECRET_ACCESS_KEY')
        )
        
        # Check AWS credentials file
        aws_creds_file = Path.home() / '.aws' / 'credentials'
        has_file_creds = aws_creds_file.exists()
        
        if not (has_env_creds or has_file_creds):
            raise ValueError(
                "No AWS credentials found.\n"
                "Either:\n"
                "1. Set AWS_ACCESS_KEY_ID and AWS_SECRET_ACCESS_KEY environment variables\n"
                "2. Configure credentials in ~/.aws/credentials\n"
                "3. Run 'aws configure' if you have AWS CLI installed"
            )

    def _initialize_client(self):
        """Initialize the Bedrock client."""
        config = Config(
            endpoint_uri=f"https://bedrock-runtime.{self.region}.amazonaws.com",
            region=self.region,
            aws_credentials_identity_resolver=EnvironmentCredentialsResolver(),
        )
        self.client = BedrockRuntimeClient(config=config)

    async def send_event(self, event_json):
        """Send an event to the stream."""
        event = InvokeModelWithBidirectionalStreamInputChunk(
            value=BidirectionalInputPayloadPart(bytes_=event_json.encode('utf-8'))
        )
        await self.stream.input_stream.send(event)

    async def _send_session_config(self):
        """Send session configuration (extracted for reuse on reconnect)."""
        # Session start
        session_start = f'''{{"event": {{"sessionStart": {{"inferenceConfiguration": {{"maxTokens": {self.max_tokens},"topP": 0.9,"temperature": {self.temperature}}}}}}}}}'''
        await self.send_event(session_start)
        
        # Prompt start
        prompt_start = f'''{{"event": {{"promptStart": {{"promptName": "{self.prompt_name}","textOutputConfiguration": {{"mediaType": "text/plain"}},"audioOutputConfiguration": {{"mediaType": "audio/lpcm","sampleRateHertz": 24000,"sampleSizeBits": 16,"channelCount": 1,"voiceId": "{self.voice_id}","encoding": "base64","audioType": "SPEECH"}}}}}}}}'''
        await self.send_event(prompt_start)
        
        # System prompt
        text_content_start = f'''{{"event": {{"contentStart": {{"promptName": "{self.prompt_name}","contentName": "{self.content_name}","type": "TEXT","interactive": false,"role": "SYSTEM","textInputConfiguration": {{"mediaType": "text/plain"}}}}}}}}'''
        await self.send_event(text_content_start)
        
        system_prompt = "You are a friendly assistant. The user and you will engage in a spoken dialog " \
                       "exchanging the transcripts of a natural real-time conversation. Keep your responses short, " \
                       "generally two or three sentences for chatty scenarios."
        text_input = f'''{{"event": {{"textInput": {{"promptName": "{self.prompt_name}","contentName": "{self.content_name}","content": "{system_prompt}"}}}}}}'''
        await self.send_event(text_input)
        
        text_content_end = f'''{{"event": {{"contentEnd": {{"promptName": "{self.prompt_name}","contentName": "{self.content_name}"}}}}}}'''
        await self.send_event(text_content_end)

    async def start_session(self):
        """Start a new session with Nova Sonic."""
        # Validate credentials first
        self._validate_credentials()
        
        if not self.client:
            self._initialize_client()
        
        # Initialize the stream
        self.stream = await self.client.invoke_model_with_bidirectional_stream(
            InvokeModelWithBidirectionalStreamOperationInput(model_id=self.model_id)
        )
        self.is_active = True
        self.stream_state = StreamState.ACTIVE
        self.reconnect_event.set()
        
        # Send session configuration
        await self._send_session_config()
        
        # Start processing responses
        self.response = asyncio.create_task(self._process_responses())

    async def _reconnect(self) -> bool:
        """Attempt to reconnect the stream."""
        try:
            self.stream_state = StreamState.RECONNECTING
            self.reconnect_event.clear()
            
            # Pause audio capture during reconnection
            was_audio_active = self.audio_input_active
            self.audio_input_active = False
            
            # Close existing stream
            if self.stream:
                try:
                    await self.stream.input_stream.close()
                except:
                    pass
            
            # Reinitialize client and stream
            self._initialize_client()
            self.stream = await self.client.invoke_model_with_bidirectional_stream(
                InvokeModelWithBidirectionalStreamOperationInput(model_id=self.model_id)
            )
            
            # Resend session configuration
            await self._send_session_config()
            
            # Resume audio input if it was active
            if was_audio_active:
                await self.start_audio_input()
                self.audio_input_active = True
            
            self.stream_state = StreamState.ACTIVE
            self.reconnect_event.set()
            return True
            
        except Exception as e:
            logger.error(f"Reconnection error: {e}")
            self.stream_state = StreamState.FAILED
            self.reconnect_event.set()
            return False

    async def start_audio_input(self):
        """Start audio input stream."""
        audio_content_start = f'''{{"event": {{"contentStart": {{"promptName": "{self.prompt_name}","contentName": "{self.audio_content_name}","type": "AUDIO","interactive": true,"role": "USER","audioInputConfiguration": {{"mediaType": "audio/lpcm","sampleRateHertz": 16000,"sampleSizeBits": 16,"channelCount": 1,"audioType": "SPEECH","encoding": "base64"}}}}}}}}'''
        await self.send_event(audio_content_start)

    async def send_audio_chunk(self, audio_bytes):
        """Send an audio chunk to the stream."""
        if not self.is_active:
            return
        
        blob = base64.b64encode(audio_bytes)
        audio_event = f'''{{"event": {{"audioInput": {{"promptName": "{self.prompt_name}","contentName": "{self.audio_content_name}","content": "{blob.decode('utf-8')}"}}}}}}'''
        await self.send_event(audio_event)

    async def end_audio_input(self):
        """End audio input stream."""
        audio_content_end = f'''{{"event": {{"contentEnd": {{"promptName": "{self.prompt_name}","contentName": "{self.audio_content_name}"}}}}}}'''
        await self.send_event(audio_content_end)

    async def end_session(self):
        """End the session."""
        if not self.is_active:
            return
        
        prompt_end = f'''{{"event": {{"promptEnd": {{"promptName": "{self.prompt_name}"}}}}}}'''
        await self.send_event(prompt_end)
        
        session_end = '''{"event": {"sessionEnd": {}}}'''
        await self.send_event(session_end)
        
        # Close the stream
        await self.stream.input_stream.close()

    async def _process_responses(self):
        """Process responses from the stream with retry logic."""
        try:
            while self.is_active:
                try:
                    output = await self.stream.await_output()
                    result = await output[1].receive()
                    
                    # Reset retry counter on successful receive
                    self.current_retry = 0
                    self.stream_state = StreamState.ACTIVE
                    
                    if result.value and result.value.bytes_:
                        response_data = result.value.bytes_.decode('utf-8')
                        json_data = json.loads(response_data)
                        
                        if 'event' in json_data:
                            # Handle content start event
                            if 'contentStart' in json_data['event']:
                                content_start = json_data['event']['contentStart']
                                self.role = content_start['role']
                                
                                if 'additionalModelFields' in content_start:
                                    additional_fields = json.loads(content_start['additionalModelFields'])
                                    if additional_fields.get('generationStage') == 'SPECULATIVE':
                                        self.display_assistant_text = True
                                    else:
                                        self.display_assistant_text = False
                            
                            # Handle text output event
                            elif 'textOutput' in json_data['event']:
                                text = json_data['event']['textOutput']['content']
                                
                                if self.role == "ASSISTANT" and self.display_assistant_text:
                                    print(f"Assistant: {text}")
                                    self.conversation_history.append({"role": "assistant", "text": text})
                                elif self.role == "USER":
                                    print(f"User: {text}")
                                    self.conversation_history.append({"role": "user", "text": text})
                            
                            # Handle audio output
                            elif 'audioOutput' in json_data['event']:
                                audio_content = json_data['event']['audioOutput']['content']
                                audio_bytes = base64.b64decode(audio_content)
                                
                                # Handle full queue
                                try:
                                    await asyncio.wait_for(self.audio_queue.put(audio_bytes), timeout=1.0)
                                except asyncio.TimeoutError:
                                    logger.warning("Audio queue full, dropping old audio")
                                    try:
                                        self.audio_queue.get_nowait()
                                        await self.audio_queue.put(audio_bytes)
                                    except:
                                        pass
                        
                except (ConnectionError, TimeoutError, asyncio.TimeoutError) as e:
                    logger.error(f"Stream error: {e}")
                    
                    if self.current_retry < self.max_retries:
                        self.current_retry += 1
                        logger.info(f"Attempting to reconnect ({self.current_retry}/{self.max_retries})...")
                        
                        # Exponential backoff
                        wait_time = self.retry_delay * (2 ** (self.current_retry - 1))
                        await asyncio.sleep(wait_time)
                        
                        # Attempt to reconnect
                        if await self._reconnect():
                            logger.info("✓ Reconnected successfully")
                            continue
                        else:
                            logger.error("✗ Reconnection failed")
                    else:
                        logger.error("Max retries reached. Ending session.")
                        self.is_active = False
                        self.stream_state = StreamState.FAILED
                        self.reconnect_event.set()
                        break
                        
        except Exception as e:
            logger.error(f"Fatal error processing responses: {e}")
            self.is_active = False
            self.stream_state = StreamState.FAILED
            self.reconnect_event.set()

    async def play_audio(self):
        """Play audio responses with reconnection support."""
        p = pyaudio.PyAudio()
        stream = p.open(
            format=FORMAT,
            channels=CHANNELS,
            rate=OUTPUT_SAMPLE_RATE,
            output=True
        )
        
        try:
            while self.is_active:
                # Wait if we're reconnecting
                if self.stream_state == StreamState.RECONNECTING:
                    await self.reconnect_event.wait()
                    
                    if self.stream_state == StreamState.FAILED:
                        break
                
                try:
                    # Use timeout to check reconnection state periodically
                    audio_data = await asyncio.wait_for(
                        self.audio_queue.get(), 
                        timeout=0.5
                    )
                    stream.write(audio_data)
                    
                except asyncio.TimeoutError:
                    # No audio available, continue loop
                    continue
                    
        except Exception as e:
            logger.error(f"Error playing audio: {e}")
        finally:
            stream.stop_stream()
            stream.close()
            p.terminate()
            logger.info("Audio playing stopped.")

    async def capture_audio(self):
        """Capture audio from microphone with reconnection support."""
        p = pyaudio.PyAudio()
        stream = p.open(
            format=FORMAT,
            channels=CHANNELS,
            rate=INPUT_SAMPLE_RATE,
            input=True,
            frames_per_buffer=CHUNK_SIZE
        )
        
        logger.info("Starting audio capture. Speak into your microphone...")
        
        await self.start_audio_input()
        self.audio_input_active = True
        
        try:
            while self.is_active:
                # Wait if we're reconnecting
                if self.stream_state == StreamState.RECONNECTING:
                    logger.warning("Audio paused during reconnection...")
                    await self.reconnect_event.wait()
                    
                    if self.stream_state == StreamState.FAILED:
                        logger.error("Reconnection failed, stopping audio capture")
                        break
                    
                    logger.info("Audio resumed after reconnection")
                
                # Capture and send audio
                try:
                    audio_data = stream.read(CHUNK_SIZE, exception_on_overflow=False)
                    
                    if self.stream_state == StreamState.ACTIVE:
                        await self.send_audio_chunk(audio_data)
                    
                    await asyncio.sleep(0.01)
                    
                except OSError as e:
                    logger.error(f"Audio device error: {e}")
                    await asyncio.sleep(0.5)
                    
        except Exception as e:
            logger.error(f"Error capturing audio: {e}")
        finally:
            self.audio_input_active = False
            stream.stop_stream()
            stream.close()
            p.terminate()
            logger.info("Audio capture stopped.")
            
            # Only send end event if stream is still active
            if self.stream_state == StreamState.ACTIVE:
                await self.end_audio_input()


async def main():
    # Create Nova Sonic client with custom settings
    nova_client = SimpleNovaSonic(
        voice_id='matthew',  # Can change to other voices
        temperature=0.7,
        max_tokens=1024
    )
    
    # Start session
    await nova_client.start_session()
    
    # Start audio playback task
    playback_task = asyncio.create_task(nova_client.play_audio())
    
    # Start audio capture task
    capture_task = asyncio.create_task(nova_client.capture_audio())
    
    logger.info("\nPress Ctrl+C to stop...\n")
    
    try:
        # Wait indefinitely
        await asyncio.Event().wait()
    except KeyboardInterrupt:
        logger.info("\n\nStopping session...")
    
    # Cleanup
    nova_client.is_active = False
    for task in [playback_task, capture_task]:
        if not task.done():
            task.cancel()
    
    await asyncio.gather(playback_task, capture_task, return_exceptions=True)
    await nova_client.end_session()
    
    if nova_client.response and not nova_client.response.done():
        nova_client.response.cancel()
    
    logger.info("Session ended")
    
    # Optionally print conversation history
    if nova_client.conversation_history:
        logger.info("\nConversation history:")
        for entry in nova_client.conversation_history:
            logger.info(f"{entry['role']}: {entry['text']}")


if __name__ == "__main__":
    # Set AWS credentials if not using environment variables
    # os.environ['AWS_ACCESS_KEY_ID'] = "your-access-key"
    # os.environ['AWS_SECRET_ACCESS_KEY'] = "your-secret-key"
    # os.environ['AWS_DEFAULT_REGION'] = "us-east-1"
    
    asyncio.run(main())
