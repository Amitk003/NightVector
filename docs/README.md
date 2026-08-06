# Documentation

Welcome to the NightVector documentation. This folder explains the project in
simple English. Start here and follow the links.

## What is NightVector

NightVector is a movie recommendation app. It does not show long lists of
similar movies. Instead, you tell the app about your situation right now:
how much time you have, your mood, who you are with, and any hard rules. The
app turns that into a "tonight vector" and returns one or two movie picks
with a match score and a simple explanation.

The goal is to end decision fatigue. One clear choice, fast, with a reason.

## Documents in this folder

- getting-started.md: how to set up and run the app on your machine.
- architecture.md: how the code is organized and how a request flows.
- ml-design.md: the machine learning parts and why they are designed this way.
- data.md: where the data comes from and how it is prepared.
- development.md: rules for working on the code, testing, and committing.

## Other useful places

- docs/getting-started.md: how to run the app.
- README.md at the repo root: a quick overview for visitors.
- The project also keeps a private memory folder (idea, roadmap, work log,
  saved instructions) that stays local and is not part of the pushed
  repository. Ask the owner if you need to see it.

## Simple summary of how it works

1. The user fills a small form (time, mood, company, energy, rules).
2. The app parses the input and builds the tonight vector.
3. Hard filters remove any movie that breaks the rules.
4. A hybrid model scores the movies that remain.
5. The app shows the top one or two picks with reasons.
6. The user accepts a pick or refines the constraints.
