import Board from "@/components/Board";

export default function Page() {
  return (
    <main className="container">
      <header className="page-header">
        <h1>Football value board</h1>
        <p className="muted">
          Top-5 league fixtures for today and tomorrow: model probabilities against bookmaker odds.
        </p>
      </header>

      <Board />

      <footer className="disclaimer">
        Statistical estimates for information only, not betting advice. Probabilities come from a simple
        form-based model and can be wrong; a positive EV is a model estimate, not a guarantee. 18+ only.
      </footer>
    </main>
  );
}
