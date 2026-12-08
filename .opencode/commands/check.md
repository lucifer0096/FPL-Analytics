---
description: Run offline tests + lint and summarise failures
---

Run this repo's offline checks and summarise any failures with file:line and the likely fix. Do not edit files unless I ask.

!`pytest -q 2>&1 | tail -60`
!`ruff check app src 2>&1 | tail -40`
