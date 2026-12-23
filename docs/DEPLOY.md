# Put the demo online (free, Hugging Face Spaces)

This gives you a public link, like `https://huggingface.co/spaces/<you>/bangla-doc-qa`,
that anyone can open. It's the link to put on your CV and LinkedIn.

The Space runs on Hugging Face's free CPU machine. It needs no PyTorch: Gemini does the
embeddings and OCR, and Groq (or Gemini) writes the answers, so the free machine is enough.

## Before you start: use fresh API keys

Keys that were ever pasted in a chat, an email or a screenshot should be replaced.
1. Groq: <https://console.groq.com/keys>, create a new key, then delete the old one.
2. Gemini: <https://aistudio.google.com/apikey>, create a new key, then delete the old one.
3. Put the new keys in your `.env` and check the app still works locally (`uv run bdqa ui`).

## Step 1: Create a Hugging Face account and a token (once)

1. Sign up at <https://huggingface.co/join>.
2. Open <https://huggingface.co/settings/tokens>, click **Create new token**, choose
   **Write**, name it `deploy`, and copy it.
3. In PowerShell, in the project folder:

   ```powershell
   cd D:\Projects\bangla-doc-qa
   uvx --from huggingface_hub hf auth login
   ```

   Paste the token when it asks (the text you paste stays invisible, that's normal).
   Answer `n` to "Add token as git credential?".

## Step 2: Deploy

```powershell
uv run --with huggingface_hub python scripts/deploy_space.py
```

The script:
- creates the Space `<you>/bangla-doc-qa` (Docker type) if it doesn't exist;
- copies your keys from `.env` into the Space as **secrets**: encrypted, never shown on
  the page, in the files or in the logs;
- sets the demo limits below as Space variables;
- uploads only the files the app needs (no `.env`, no `storage/`).

It prints the Space link at the end. The first build takes about 3 to 5 minutes; watch
it under the **Logs** tab. When it says `Running`, open the **App** tab and ask one of
the example questions.

Changed the code? Run the same command again; it updates the same Space.

## Demo limits (protect your free quota)

| Variable | Demo value | What it does |
| --- | --- | --- |
| `BDQA_DEMO_MODE` | `true` | Shows a "public demo, don't upload private files" notice |
| `BDQA_MAX_UPLOAD_MB` | `5` | Largest file a visitor can upload |
| `BDQA_MAX_DOCUMENTS` | `20` | Uploads stop once this many documents are loaded |
| `BDQA_MAX_OCR_PAGES` | `5` | Scanned pages read per PDF (each is one API call) |
| `BDQA_MAX_QUESTIONS_PER_MINUTE` | `5` | Per visitor |
| `BDQA_MAX_QUESTIONS_PER_DAY` | `300` | For all visitors together; after that the app asks people to come back tomorrow |

Change any of them in the Space's **Settings > Variables and secrets**; the Space
restarts with the new value.

## Good to know

- Uploaded files live only until the Space restarts. The three sample PDFs are loaded
  again on every start, so the demo always has something to ask about.
- A free Space sleeps after 48 hours without visitors. The next visitor wakes it up,
  which takes about a minute.
- After the first deploy, put the link at the top of `README.md` (the "Live demo" line).
