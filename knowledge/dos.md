# Denial of Service (DoS)

A DoS-class prediction indicates traffic patterns associated with exhausting
network or service resources. It is not proof that a service is under attack.

Defensive checks and fixes:
- Compare request rates, connection counts, and resource utilization with the
  service's normal baseline.
- Check affected services, source distribution, and upstream network telemetry.
- Apply approved rate limits, filtering, or upstream DDoS protections when the
  evidence supports it.
- Preserve relevant logs and confirm that mitigations do not block legitimate
  traffic.
