# Nova Sonic Speech-to-Speech AI

A real-time speech-to-speech conversational AI application using AWS Bedrock's Nova Sonic model. Features automatic error recovery, bidirectional audio streaming, and natural voice conversations.

## Features

- Real-time voice conversations with AI
- Automatic reconnection with exponential backoff
- Low-latency audio streaming (16kHz input, 24kHz output)
- Configurable voice, temperature, and response length
- Comprehensive logging and error handling
- Secure credential management

## Prerequisites

- Python 3.8+
- AWS account with Bedrock access
- Microphone and speakers
- AWS credentials (Access Key ID and Secret Access Key)

## Installation

1. Clone the repository:
```bash
git clone https://github.com/yourusername/nova-sonic-speech.git
cd nova-sonic-speech
```

2. Install dependencies:
```bash
pip install pyaudio aws-sdk-bedrock-runtime smithy-aws-core python-dotenv
```

3. Set up AWS credentials:
```bash
cp .env.example .env
```
Edit `.env` and add your AWS credentials:
```
AWS_ACCESS_KEY_ID=your-access-key-here
AWS_SECRET_ACCESS_KEY=your-secret-key-here
AWS_DEFAULT_REGION=us-east-1
```

## Usage

Run the application:
```bash
python nova_sonic.py
```

- Start speaking into your microphone
- The AI will respond with voice
- Press `Ctrl+C` to stop

## Configuration

You can customize the AI behavior in the `main()` function:

```python
nova_client = SimpleNovaSonic(
    voice_id='matthew',    # Voice options: matthew, joanna, etc.
    temperature=0.7,       # 0.0-1.0 (lower = more focused)
    max_tokens=1024        # Maximum response length
)
```

## Architecture

- **PyAudio**: Handles microphone input and speaker output
- **AWS Bedrock**: Manages bidirectional streaming connection
- **Nova Sonic**: Processes speech-to-speech in real-time
- **Asyncio**: Concurrent audio capture, playback, and stream processing

## Cost Estimate

AWS Bedrock Nova Sonic pricing (US East regions):
- Audio input: $0.00024 per second
- Audio output: $0.00048 per second

Example: A 5-minute conversation costs approximately $0.11

## Error Handling

The application includes:
- Automatic reconnection on network failures (up to 3 retries)
- Exponential backoff (2s, 4s, 8s)
- Audio stream pause/resume during reconnection
- Graceful shutdown on Ctrl+C

## Security

- Credentials stored in `.env` file (not committed to git)
- `.gitignore` prevents accidental credential exposure
- Follow AWS IAM best practices

## Troubleshooting

**"No AWS credentials found"**
- Ensure `.env` file exists and contains valid credentials
- Verify `python-dotenv` is installed

**No audio input/output**
- Check microphone/speaker permissions
- Verify audio devices are working

**High latency**
- Check internet connection
- Try a closer AWS region

## License

MIT License - feel free to use for your projects

## Acknowledgments

Built with AWS Bedrock Nova Sonic for real-time conversational AI
