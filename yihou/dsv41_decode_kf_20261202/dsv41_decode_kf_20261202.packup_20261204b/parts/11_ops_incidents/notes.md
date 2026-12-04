# Notes (part 11)

- Open question: after the 10:40Z delete (~2.0 GB) /home/yihou was still 99% / 1.5G free; at 15:48Z it is 76% / 25G
  free. What wrote during 09:00-10:40 and what freed space after 10:40 was not measured here. The leader's
  `find -mmin` scans at 09:41 and 10:40 returned nothing within their timeouts.
- KB truncation mechanism as recorded by the reviewer: in-place `open('w')` rewrites on a full quota left 0-byte files;
  remedy used: restore from sealed v0 + temp-file + rename writes.
- The delete review pass 2a counted references in the kb_handoffs store, but the transcript only shows the follow-up
  grep for kit_r3 + ab_overlay6; the store hits were not inspected in that transcript.
- Leader-transcript gap: no entries between 09:20:02Z and 09:39:32Z, so the move of assets_backup to /var/tmp and the
  user OK for deleting it from home are only recorded in mission.md (lines 196-197), not seen first-hand here.
- User asked for backups under /data/yihou (08:53Z); actual location /var/tmp/yihou (same root filesystem).
- Memory `crusoe-one-node-at-a-time` says "openai DCPT"; the user's words were "openai dccs".
- This part's builder (subagent) wrote one scratch file outside the part, `/tmp/yihou_pk11_del_review.txt` (8183 B,
  the delete-review transcript extraction); its content is `results/delete_review_passes_20261204.transcript.txt`.
  Not deleted (outside a yihou/ dir); left for the user.
