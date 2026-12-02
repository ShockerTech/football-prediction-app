import type { Metadata } from "next";
import "./globals.css";

export const metadata: Metadata = {
  title: "Football value board",
  description: "Today's and tomorrow's fixtures with model probabilities, bookmaker odds and expected value.",
};

export default function RootLayout({ children }: { children: React.ReactNode }) {
  return (
    <html lang="en">
      <body>{children}</body>
    </html>
  );
}
