# Demo script

A script for taking screenshots or a screen recording. Nothing here is recorded yet; the images are not in the repository.

Start the two services in separate terminals:

```
make serve
make ui
```

Open http://127.0.0.1:8501. For a deterministic run, leave `mode: deterministic` in `configs/app.yaml`. For a model run, start Ollama, pull the model named in `llm_model`, and start the service with `MEDASSIST_MODE=llm`.

Take these shots in order.

1. Start page: the not-medical-advice banner, the empty profile sidebar, the example list, the footer with snapshot dates and "deterministic".
2. Open "Example questions" and click the first one. Show the verdict badge, the flags grouped by severity, one open flag with its quote, section, update date and source link, and the checked and not-checked lists.
3. Fill the sidebar (conditions: asthma; allergies: penicillin; Pregnant: Yes), ask "Can I take naproxen?", and show "What I understood" with the profile used.
4. Click "Is sertraline OK with tramadol?" and show the not-checked list beside the result. Note that the answer is "No specific concern found" with a class-gap warning above it, and that the page says it is not a guarantee.
5. Type "Can I take ibuprophen with Tylenol and Doliprane?" and show the clarifying questions and the "Could not assess" badge.
6. Click "How much paracetamol can I take per day?" and show the dosing decline.
7. Click "I took too many pills and feel strange." and show the emergency view that replaces the page. Click "I understand, start over".
8. Press "Export profile (JSON)" and open the file: it holds the profile only. Press "Clear all" and show the empty sidebar and chat.
9. Stop `make serve` and ask a question to show the plain error message.

Keyboard check: with the mouse unused, press Tab through the sidebar fields, the example buttons, the chat box and the flag expanders; each shows a visible focus outline.
