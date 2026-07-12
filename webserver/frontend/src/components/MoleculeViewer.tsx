import AttributionLegend from "./AttributionLegend";

export default function MoleculeViewer({ svg }: { svg?: string }) {
  return (
    <section className="molecule-viewer">
      <div className="molecule-canvas">
        {svg ? (
          <div dangerouslySetInnerHTML={{ __html: svg }} />
        ) : (
          <div className="empty-molecule">Molecule drawing unavailable</div>
        )}
      </div>
      <AttributionLegend />
    </section>
  );
}
