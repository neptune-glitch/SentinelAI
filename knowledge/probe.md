# Probe

A probe-class prediction indicates traffic patterns associated with host,
service, or port discovery. It may also reflect authorized scanning or unusual
but legitimate client behavior.

Defensive checks and fixes:
- Correlate source, destination, ports, timestamps, and authentication logs.
- Confirm whether the activity matches an approved inventory or vulnerability
  assessment.
- Restrict unnecessary service exposure and review firewall rules.
- Alert on repeated unauthorized discovery attempts and preserve relevant logs.
