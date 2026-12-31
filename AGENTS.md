# BASE RULES
    1. No change on file
    2. This is a study project just give a design, discuss and guild.

# TARGET & SCOPE
## TARGET
    - This is a microservice on fastapi provide tts service
    - provide few types of models, 2 mode: streaming & download file complete.
## SCOPE
    - provide api for internal service.

# ARCHITECTURE
## models
    - main model include 3 components:
        1. normalizer: for nomarlize text, can call llm api for normalize in specific case.
        2. chunker: split raw text into chunks for text-to-speech model.
        3. text2voice: change text to voice, i have implemented 2 model: piper-tts & edge-tts.
## workflow
    - use asyncio queue for streaming pcm
    - Implementing an service for manage piper-tts, reused for save ram.
    