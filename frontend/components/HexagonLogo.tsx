interface HexagonLogoProps {
  className?: string;
}

export function HexagonLogo({ className = "h-6 w-6" }: HexagonLogoProps) {
  return (
    <svg
      viewBox="0 0 24 24"
      fill="none"
      aria-hidden="true"
      className={className}
    >
      <polygon
        points="12,2.2 20.5,7.1 20.5,16.9 12,21.8 3.5,16.9 3.5,7.1"
        stroke="#34D399"
<<<<<<< HEAD
        strokeWidth="2.1"
=======
        strokeWidth="2.2"
>>>>>>> hf/main
        strokeLinejoin="round"
        strokeLinecap="round"
      />
    </svg>
  );
}
