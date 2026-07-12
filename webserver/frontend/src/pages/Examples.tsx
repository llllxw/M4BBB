const downloads = [
  {
    title: "Benchmark dataset",
    description: "The benchmark dataset of positive and negative samples used in this work can be downloaded here.",
    href: "/downloads/benchmark_dataset.csv",
    filename: "benchmark_dataset.csv",
    meta: "13,270 compounds with ID, name, SMILES, and BBB permeability label."
  },
  {
    title: "External independent test set",
    description: "The samples in external independent test can be downloaded here.",
    href: "/downloads/external_independent_test_set.csv",
    filename: "external_independent_test_set.csv",
    meta: "51 literature-supported compounds used for external independent validation."
  }
];

export default function Examples() {
  return (
    <div className="page-stack">
      <section className="input-card download-page">
        <p className="eyebrow">Download</p>
        <h2>Datasets used in this work</h2>
        <p className="download-intro">
          This page provides the benchmark training dataset and the external independent test set used for M4BBB
          development and validation.
        </p>
        <div className="download-grid">
          {downloads.map((item) => (
            <article className="download-card" key={item.href}>
              <div>
                <h3>{item.title}</h3>
                <p>{item.description}</p>
                <span>{item.meta}</span>
              </div>
              <a href={item.href} download={item.filename}>
                Download CSV
              </a>
            </article>
          ))}
        </div>
      </section>
    </div>
  );
}
