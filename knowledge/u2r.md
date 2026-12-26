# User to Root (U2R)

A U2R-class prediction indicates patterns associated with privilege escalation
from a local user context. The prediction alone does not establish that
privilege escalation succeeded.

Defensive checks and fixes:
- Review process execution, privilege changes, endpoint telemetry, and system
  logs around the alert time.
- Patch affected systems and remove unnecessary local privileges.
- If compromise is confirmed, isolate affected systems through approved
  incident-response procedures and preserve evidence.
