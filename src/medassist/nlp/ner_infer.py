"""Tag chemical and disease mentions in a message with a fine-tuned encoder."""

from medassist.nlp.bio import mentions, words


class NerTagger:
    def __init__(self, path, device=None):
        import torch
        from transformers import AutoModelForTokenClassification, AutoTokenizer

        self.torch = torch
        self.tok = AutoTokenizer.from_pretrained(path)
        self.model = AutoModelForTokenClassification.from_pretrained(path).eval()
        self.device = device or "cpu"
        self.model.to(self.device)
        self.id2label = {int(k): v for k, v in self.model.config.id2label.items()}

    def tag(self, text):
        """List of (type, text, start, end) for the chemicals and diseases in the text."""
        ws = words(text)
        if not ws:
            return []
        enc = self.tok([w for w, _, _ in ws], is_split_into_words=True, truncation=True,
                       max_length=256, return_tensors="pt")  # fmt: skip
        with self.torch.no_grad():
            logits = self.model(**{k: v.to(self.device) for k, v in enc.items()}).logits[0]
        guessed = logits.argmax(-1).tolist()
        tags, last = ["O"] * len(ws), None
        for i, w in enumerate(enc.word_ids(0)):
            if w is not None and w != last:
                tags[w] = self.id2label[guessed[i]]
            last = w
        return mentions(text, ws, tags)
