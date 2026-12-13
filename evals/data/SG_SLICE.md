# Singapore slice (`sg_slice.csv`)

Real scam messages sent to people in Singapore, used only for scoring and never for training or tuning. The report shows this slice separately from the public data.

## Scam rows (`sg-001` to `sg-035`)

- **Source:** screenshots in the annexes of Singapore Police Force advisories on police.gov.sg, published 2022–2026. Each row's `source_url` is the advisory page.
- **Collected:** 2026-12-13, by transcribing the screenshot images. The advisories give the messages only as images, not as page text.
- **Transcription rules:**
  - Text is copied as shown, line breaks included.
  - Where the police redacted something, the row says `[redacted]`. Links blurred by the police are marked `[link redacted in source]`.
  - Words partly hidden under a "FAKE" stamp were filled in only where context left a single obvious reading (e.g. "parcel", "identity to resume normal use"). Messages too obscured to read were left out.
- **Senders:**
  - Shown as they appear in the screenshot.
  - Masked digits in phone numbers are replaced with `0`, keeping the country code and length roughly right so the sender check still sees "foreign" or "+65 personal".
  - `Unknown` means the screenshot hides the sender.
- **Left out:** fake websites, emails, fake court documents, and Apple settings screenshots. The slice is text messages only: SMS, iMessage, WhatsApp and Telegram.
- **Page attribution to check:** `sg-021` (attributed to the 2022-10-12 advisory) and `sg-027` (attributed to the 2022-01-31 advisory) came from two pages fetched together. The image-to-page mapping for these two is inferred.

## Legit rows (to add)

- 40–60 real non-scam messages from Matthew's own phone: bank OTPs and transaction alerts, deliveries, appointments, and promotions he signed up for.
- Remove names, account numbers, addresses and one-time codes; replace them with `[redacted]`.
- Use ids `sg-l01`, `sg-l02`, …, with `label` = `safe`, or `spam` for unwanted marketing, and `source_url` = `own phone`.

## Verification

Every row starts as `verified=no`, and `evals.data.load_slice("sg")` refuses to load the slice until every row says `yes`. Before setting a row to `yes`:
1. Open its `source_url`.
2. Compare the text against the screenshot.
3. Confirm the label.
