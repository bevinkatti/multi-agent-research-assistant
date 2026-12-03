import type { Metadata } from "next";
import { GeistSans } from "geist/font/sans";
import { GeistMono } from "geist/font/mono";
import "katex/dist/katex.min.css";
import "./globals.css";

export const metadata: Metadata = {
  applicationName: "RESEARCH ASSISTANT",
  title: "Research Assistant · Multi-Agent AI Workspace",
  description:
    "A multi-agent research system that searches, analyzes, criticizes, and synthesizes answers using LangGraph, Groq, ChromaDB, and RAGAS.",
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
      <body className="openai-ambient min-h-screen bg-[#0B0B0F] font-sans text-[#F4F4F5] antialiased selection:bg-violet-500/30 selection:text-white">
        {children}
      </body>
    </html>
  );
}
