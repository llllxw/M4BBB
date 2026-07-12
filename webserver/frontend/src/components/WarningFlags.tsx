export default function WarningFlags({ flags }: { flags: string[] }) {
  if (!flags.length) {
    return <span className="quiet">No major warning flags</span>;
  }
  return (
    <div className="flag-list">
      {flags.map((flag) => (
        <span className="warning-flag" key={flag}>
          {flag}
        </span>
      ))}
    </div>
  );
}
