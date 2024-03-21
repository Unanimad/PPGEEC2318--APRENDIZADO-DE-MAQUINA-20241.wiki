# Designing Machine Learning Systems

> Tendências de hoje podem ser notícias antigas amanhã.

Esta frase, retirada do livro [Designing Machine Learning Systems](https://www.amazon.com.br/Designing-Machine-Learning-Systems-English-ebook/dp/B0B1LGL2SR), ilustra a rapidez com que as mudanças impactam costumes e a vida das pessoas, em qualquer contexto. Novas tendências exigem adaptações constantes, seja no ambiente corporativo, nas universidades ou em laboratórios de pesquisa.

## A necessidade de adaptabilidade e os desafios do aprendizado de máquina

As soluções de aprendizado de máquina só são úteis se os dados apresentarem padrões que possam ser aprendidos. Padrões simples, como calcular a média de um conjunto de números, não justificam o uso de tais ferramentas. Já padrões complexos, como o preço do aluguel imobiliário, preços de ações, clima, sugestão de livros, sumarização de conteúdos e edição de fotos, são exemplos de áreas onde o aprendizado de máquina pode ser aplicado com grande potencial.

Com o sucesso do aprendizado profundo, empresas cada vez mais recorrem ao aprendizado de máquina para solucionar desafios do dia-a-dia. No entanto, o simples uso de algoritmos não garante o sucesso. É fundamental desenhar todo o sistema para garantir sua fluidez e eficiência. O livro cita o exemplo do Google, onde os usuários abandonam páginas que demoram mais de três segundos para carregar.

**Quando usar o aprendizado de máquina?**

A resposta é simples, mas a implementação pode não ser: _quando houver um padrão que precise ser aprendido e um resultado que precisa ser previsto_.

**Mas, e se o padrão mudar?**

Embora amarrar a regra de negócio no código possa parecer uma solução simples, é importante lembrar que os padrões mudam constantemente. Adaptar o código a cada mudança torna-se inviável.

Os dados, principal combustível para os algoritmos de aprendizado de máquina, frequentemente se apresentam sujos e sem um padrão claro. Se em ambientes de pesquisa os dados podem ser estáticos e com tamanho e variação conhecidos, em produção o cenário é frequentemente mais complexo e "nebuloso".