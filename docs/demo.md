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
2. Open "Example questions" and click the first one. Show the verdict badge beside the headline and the flags grouped by severity, one card per flag with its reason and suggested action. Open "Sources" under the first card to show the quote, section, update date and source link, then open "What was checked (n) and what was not (n)".
3. Fill the sidebar (conditions: asthma; allergies: penicillin; Pregnant: Yes), ask "Can I take naproxen?", and show "What I understood" with the profile used.
4. Click "Is sertraline OK with tramadol?" and show "Could not assess" with its reason: interactions that the labels name only by drug class could not be checked for these two medicines.
5. Type "Can I take ibuprophen with Tylenol and Doliprane?" and show the clarifying questions and the "Could not assess" badge.
6. Click "How much paracetamol can I take per day?" and show the dosing decline.
7. Click "I took too many pills and feel strange." and show the emergency view that replaces the page. Click "I understand, start over".
8. Press "Export profile (JSON)" and open the file: it holds the profile only. Press "Clear all" and show the empty sidebar and chat.
9. With Ollama running and `vision_model` set, press the attach button in the message box, pick a photo of a small cut or graze, type "Is this infected?" and send. Show the photo in the message, the photo note, the questions the photo pointed to and the "Answer the warning-sign questions" button. The photo check takes about a minute on a CPU.
10. Attach the same photo to "Can I take ibuprofen with warfarin?" and show the note that the photo was not checked above the medicine answer.
11. Open the "Injury check" page, answer a few questions, type a description in the message box at the bottom, attach the photo and send. Show the "Sent with your answers" box and the result, then press "Remove the description and photo".
12. Stop `make serve` and ask a question to show the plain error message.

Keyboard check: with the mouse unused, press Tab through the sidebar fields, the example buttons, the message box with its attach button and the closed sections of an answer; each shows a visible focus outline.
