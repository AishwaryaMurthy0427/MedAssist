# MedAssist

A locally runnable assistant for medication-safety questions about prescriptions, aware of the patient's history. It flags possible concerns and shows the label or database text behind each flag.

## Install and run

```
make setup
make test
```

## What it is not

- It does not diagnose, prescribe, or tell anyone to stop, start or change a medicine.
- It does not calculate or adjust doses.
- It is not clinically validated, approved by any regulator, or a medical device.
- It does not store personal health data by default; profile data stays in the session.
- It does not use paid APIs or paid datasets.

It is an information tool for preparing a conversation with a pharmacist or prescriber.
