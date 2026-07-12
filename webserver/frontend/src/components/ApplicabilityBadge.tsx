import type { ApplicabilityDomain } from "../types";

export default function ApplicabilityBadge({ value }: { value: ApplicabilityDomain }) {
  return <span className={`badge ad-${value.toLowerCase().replaceAll("-", "").replaceAll(" ", "")}`}>{value}</span>;
}
