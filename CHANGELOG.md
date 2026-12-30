# Changelog

## v1.2.0 (2026-12-30)

Clearer, safer answers: the bot no longer assumes the person writing is a victim, gives the
full answer at once, and takes contact details only from a curated list.

### What users will notice

- **No assumptions about who is writing.** Witnesses, relatives and helpers are no longer
  addressed as if they were injured or bereaved. When it isn't clear, the bot asks.
- **The full answer straight away.** The summary, which often said "not enough information"
  above sections that had some, is gone. Each reply gives the rights, how to apply and the
  conditions, then whom to contact.
- **Whom to contact, in every reply.** Contact details have their own message, in one format.
- **Emotional support.** When someone describes distress in Hebrew, Arabic or English, the
  ERAN 1201 line is always included.
- **New buttons:** Report conversation and Start over. Add details and Show sources stay.
- **Removed buttons:** Full details, What's my next step, More options, and the
  "Helped me" / "Didn't help" rating.

### Contact details

- Names and numbers come only from `contacts.json`, with standard names in Hebrew, Arabic and
  English. The model cannot write a phone number or email address itself.
- Reviewers can correct the list from a CSV sheet. Edits appear in the next answer, without a
  restart.

### Upgrading

- **Copy `contacts.json` to the server** together with the corpus (`data/static/`). It is not
  in git. Without it, answers contain no contact details at all.
- New optional settings, described in `.env.example`: `EILAF_CONTACTS` (default `1`),
  `EILAF_CONTACTS_MAX` (default `8`) and `EILAF_SUPPORT_CONTACT` (default `c-1201`).
- The weekly report and the retrieval test set receive no new user ratings from this version.

### Known limitations

- The corpus has very little about witnesses, so those answers can be thin or imprecise.
- The new Arabic texts have not been checked by an Arabic speaker, and no entry in the
  contacts list has been marked as reviewed yet.
