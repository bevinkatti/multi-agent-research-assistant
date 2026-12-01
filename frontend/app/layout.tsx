import type { Metadata } from "next";
import { GeistSans } from "geist/font/sans";
import { GeistMono } from "geist/font/mono";
import "katex/dist/katex.min.css";
import "./globals.css";

export const metadata: Metadata = {
  title: "Research Assistant · Multi-Agent Workbench",
  description:
    "Enterprise multi-agent research workbench powered by LangGraph, Groq, ChromaDB RAG, Critic verification, and RAGAS evaluation.",
};

export default function RootLayout({
  children,
}: Readonly<{
  children: React.ReactNode;
}>) {
  return (
    <html
      lang="en"
      className={`${GeistSans.variable} ${GeistMono.variable} dark`}
    >
      <body className="ambient-canvas min-h-screen bg-[#0B0E14] font-sans text-[#F1F5F9] antialiased selection:bg-indigo-500/30 selection:text-white">
        {children}
      </body>
    </html>
  );
}
