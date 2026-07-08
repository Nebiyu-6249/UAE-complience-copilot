import type { Metadata } from "next";
import Link from "next/link";
import "./globals.css";

export const metadata: Metadata = {
  title: "UAE Compliance Copilot",
  description:
    "Retrieval-augmented Q&A over UAE VAT, corporate tax, and labour law with exact citations.",
};

export default function RootLayout({
  children,
}: {
  children: React.ReactNode;
}) {
  return (
    <html lang="en">
      <body>
        <header className="border-b border-slate-200 bg-white">
          <div className="mx-auto flex max-w-4xl items-center justify-between px-4 py-3">
            <Link href="/" className="flex items-center gap-2 font-semibold">
              <span className="text-lg">🇦🇪</span>
              <span>UAE Compliance Copilot</span>
            </Link>
            <nav className="flex gap-4 text-sm text-subtle">
              <Link href="/" className="hover:text-ink">
                Chat
              </Link>
              <Link href="/admin" className="hover:text-ink">
                Admin
              </Link>
            </nav>
          </div>
        </header>
        <main className="mx-auto max-w-4xl px-4 py-6">{children}</main>
      </body>
    </html>
  );
}
