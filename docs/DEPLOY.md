# Put the demo online

This gives you a public link to put on your CV and LinkedIn. The app needs no PyTorch: Gemini
does the embeddings, OCR and answers, so a small free machine is enough (about 330 MB of
memory in use).

Use a fresh API key. A key that was ever pasted in a chat, an email or a screenshot should be
replaced first, at <https://aistudio.google.com/apikey>.

## Option A: Render (free)

Render builds the `Dockerfile` straight from the public GitHub repository.

1. Sign up at <https://render.com>.
2. Click **New > Web Service**, choose **Public Git Repository**, and paste the repository
   address.
3. Set **Language** to **Docker**, **Branch** to `main`, and the instance type to **Free**.
4. Under environment variables, add the ones below. Your key goes only here, never in the
   repository.

   | Name | Value |
   | --- | --- |
   | `BDQA_LLM_API_KEY` | your Gemini key |
   | `BDQA_LLM_MODEL` | `gemini-3.5-flash-lite` |
   | `BDQA_API_EMBEDDING_MODEL` | `gemini-embedding-2` |
   | `PORT` | `7860` |
   | `BDQA_DEMO_MODE` | `true` |
   | `BDQA_MAX_UPLOAD_MB` | `5` |
   | `BDQA_MAX_DOCUMENTS` | `20` |
   | `BDQA_MAX_OCR_PAGES` | `5` |
   | `BDQA_MAX_QUESTIONS_PER_MINUTE` | `5` |
   | `BDQA_MAX_QUESTIONS_PER_DAY` | `300` |

5. Click **Deploy web service**. When the build is done, open the `onrender.com` link at the
   top of the page and ask one of the example questions.

A free Render service sleeps after 15 minutes without visitors. The next visitor waits about a
minute while it wakes up.

## Option B: Hugging Face Spaces (paid plan)

Hugging Face now needs a paid plan (PRO) to create a Docker Space. If you have one, log in with
`uvx --from huggingface_hub hf auth login` (use a **Write** token), then run:

```powershell
uv run --with huggingface_hub python scripts/deploy_space.py
```

The script creates the Space, copies the keys from your `.env` as encrypted secrets, and sets
the demo limits. Run it again to update the same Space.

## Demo limits (protect your free quota)

| Variable | Demo value | What it does |
| --- | --- | --- |
| `BDQA_DEMO_MODE` | `true` | Shows a "public demo, don't upload private files" notice |
| `BDQA_MAX_UPLOAD_MB` | `5` | Largest file a visitor can upload |
| `BDQA_MAX_DOCUMENTS` | `20` | Uploads stop once this many documents are loaded |
| `BDQA_MAX_OCR_PAGES` | `5` | Scanned pages read per PDF (each is one API call) |
| `BDQA_MAX_QUESTIONS_PER_MINUTE` | `5` | Per visitor |
| `BDQA_MAX_QUESTIONS_PER_DAY` | `300` | For all visitors together; after that the app asks people to come back tomorrow |

Change any of them under **Environment** in Render, or **Settings > Variables and secrets** on
Hugging Face. The app restarts with the new value.

## Good to know

- Uploaded files live only until the app restarts or goes to sleep. The three sample PDFs are
  loaded again on every start, so the demo always has something to ask about.
- Gemini's free tier embeds 1,000 passages a day. A large PDF can use a few hundred of them.
- After the first deploy, put the link at the top of `README.md` (the "Live demo" line).
