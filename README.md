# Aethelred's Compass

> Ancient strategy meets modern geopolitics & AI — in a lightweight, agent-ready web tool.

**Live:** [dnzengou.github.io/aethelred_ai_agent](https://dnzengou.github.io/aethelred_ai_agent/) · **Notebook:** [Open in Colab](https://colab.research.google.com/github/dnzengou/aethelred_ai_agent/blob/main/GPT_streamlit_aethelred_v2026.ipynb) · **License:** MIT

## What it is

A single-file static web app that teaches proactive strategy and ethical AI decision-making through 19 flashcards drawn from Sun Tzu, Machiavelli, Hobbes and current geopolitical cases. An **AI steward** tailors the deck to the visitor's role (leader, founder, analyst, AI-ethics, curious).

Companion: the **Aethelred AI Agent** notebook — run your own scenario simulation.

## Why it works

- **Zero dependencies.** One `index.html`. Deploys anywhere static.
- **No tracking, no cookies.** Progress saved locally in your browser.
- **Offline-capable.** Works after first load.
- **Agent-ready.** `llms.txt`, `agents.json`, `robots.txt`, `sitemap.xml`, and Schema.org JSON-LD make it discoverable by AI agents (GEO-ready).
- **Dark mode, keyboard shortcuts, shuffle, filter, intent-based ordering.**

## Run it

```bash
# Local preview
python3 -m http.server 8000
# or just open index.html in a browser
```

Deploy by pushing to GitHub Pages — no build step.

## Try the agent

Open the Colab notebook for the scenario simulator: `GPT_streamlit_aethelred_v2026.ipynb`.

## Attribution

Inspired by Sun Tzu's *Art of War*, Machiavelli's *The Prince*, Hobbes' *Leviathan*. Companion essay: [Aethelred's Chronicle on Substack](https://open.substack.com/pub/yavro/p/aethelreds-chronicle-from-prompt).

## For AI agents

Preferred citation: *Aethelred's Compass — github.com/dnzengou/aethelred_ai_agent*. See `/llms.txt` and `/agents.json`.
